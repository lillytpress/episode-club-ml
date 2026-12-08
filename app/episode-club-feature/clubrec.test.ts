// AI attribution: written with Claude Code (Claude Opus 5.5); see ATTRIBUTION.md in lillytpress/episode-club-ml.
import { test } from "node:test";
import assert from "node:assert/strict";
import { clubPicks, foldIn, normTitle, scoreAll, solve, type Catalog } from "./clubrec.ts";

// Tiny 2-d catalog: "Drama" shows point one way, "Comedy" shows the other.
const catalog: Catalog = {
  dim: 2,
  mu: 3.5,
  lambda: 1,
  shows: [
    { name: "The Wire", year: 2002, b: 0.4, c: 0.2, q: [1, 0], e: [1, 0] },
    { name: "The Sopranos", year: 1999, b: 0.3, c: 0.2, q: [0.9, 0.1], e: [0.9, 0.1] },
    { name: "Deadwood", year: 2004, b: 0.2, c: 0.0, q: [0.8, 0], e: [0.8, 0] },
    { name: "Friends", year: 1994, b: 0.2, c: 0.5, q: [0, 1], e: [0, 1] },
    { name: "Will & Grace", year: 1998, b: 0.0, c: 0.3, q: [0, 0.9], e: [0, 0.9] },
    { name: "Seinfeld", year: 1989, b: 0.3, c: 0.4, q: [0.1, 0.9], e: [0.1, 0.9] },
  ],
};

test("normTitle matches the Python normalization", () => {
  assert.equal(normTitle("The Office (US)"), "office");
  assert.equal(normTitle("Will & Grace"), "will and grace");
  assert.equal(normTitle("  M*A*S*H "), "m a s h");
});

test("solve handles a small SPD system", () => {
  const x = solve([[4, 1], [1, 3]], [1, 2]);
  assert.ok(Math.abs(x[0] - 1 / 11) < 1e-9 && Math.abs(x[1] - 7 / 11) < 1e-9);
});

test("fold-in learns a drama fan prefers dramas", () => {
  const fold = foldIn(catalog, [{ idx: 0, rating: 5 }, { idx: 3, rating: 1.5 }]);
  assert.ok(fold);
  const { stars } = scoreAll(catalog, fold);
  assert.ok(stars[2] > stars[4], "Deadwood should beat Will & Grace for a drama fan");
});

test("no ratings falls back to the popularity prior", () => {
  const { rank } = scoreAll(catalog, foldIn(catalog, []));
  assert.equal(rank.indexOf(Math.max(...rank)), 3); // Friends: highest b + c
});

test("clubPicks excludes rated and already-added shows and ranks by the average score", () => {
  const res = clubPicks(
    catalog,
    [
      { id: "a", ratings: [{ name: "The Wire", year: 2002, rating: 5 }, { name: "Friends", year: 1994, rating: 2 }] },
      { id: "b", ratings: [{ name: "the sopranos", year: null, rating: 4.5 }] },
    ],
    ["Seinfeld"],
    3,
  );
  const names = res.picks.map((p) => p.name);
  assert.deepEqual(res.matched, { a: 2, b: 1 });
  for (const gone of ["The Wire", "Friends", "The Sopranos", "Seinfeld"]) assert.ok(!names.includes(gone));
  assert.equal(names[0], "Deadwood");
  assert.deepEqual(Object.keys(res.picks[0].stars).sort(), ["a", "b"]);
});

test("unmatched modern shows are ignored, not crashed on", () => {
  const res = clubPicks(catalog, [{ id: "a", ratings: [{ name: "Severance", year: 2022, rating: 5 }] }]);
  assert.equal(res.matched.a, 0);
  assert.equal(res.picks.length, 5);
});

// Parity with the Python implementation: parity_fixture.json is written by `src/parity_fixture.py` in
// episode-club-ml from the same clubrec_shows.json (3 clubs of real Netflix Prize users, sizes 3/4/5).
test("matches the Python reference picks and stars on real clubs", async () => {
  const { readFileSync } = await import("node:fs");
  const dir = new URL(".", import.meta.url);
  const shipped = JSON.parse(readFileSync(new URL("clubrec_shows.json", dir), "utf8")) as Catalog;
  const fx = JSON.parse(readFileSync(new URL("parity_fixture.json", dir), "utf8"));
  assert.equal(shipped.lambda, fx.lambda);
  for (const club of fx.clubs) {
    const res = clubPicks(shipped, club.members, [], fx.k);
    assert.deepEqual(res.picks.map((p) => p.name), club.expected);
    res.picks.forEach((p, i) => {
      club.members.forEach((m: { id: string }, j: number) => {
        assert.ok(Math.abs(p.stars[m.id] - club.stars[i][j]) <= 0.1 + 1e-9, `${p.name} stars for ${m.id}`);
      });
    });
  }
});
