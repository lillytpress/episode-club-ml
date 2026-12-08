// ClubRec "classic picks": a TypeScript port of the fold-in + group scoring from the
// ECE 386 project (episode-club-ml: src/foldin.py, src/groups.py). Pure functions, no imports,
// so they're unit-testable with plain `node --test`.
//
// The model was trained in PyTorch on Netflix Prize TV ratings (403 shows, pre-2006). For a club we
// fit each member's user vector from their ratings of catalog shows, holding the show parameters
// fixed, then score every show and average the members' scores. Average beat least misery in the project's
// club simulation (higher member hit rate, no measurable drop in misery), so the app uses average.
//
// AI attribution: written with Claude Code (Claude Opus 5.5); see ATTRIBUTION.md in lillytpress/episode-club-ml.

export type CatalogShow = { name: string; year: number | null; b: number; c: number; q: number[]; e: number[] };
export type Catalog = { dim: number; mu: number; lambda: number; shows: CatalogShow[] };

export type MemberRatings = { id: string; ratings: { name: string; year: number | null; rating: number }[] };
export type ClassicPick = {
  name: string;
  year: number | null;
  /** Group score: the mean of the members' ranking scores. */
  score: number;
  /** Predicted stars (1-5) per member id, from the rating head. */
  stars: Record<string, number>;
};
export type ClassicPicksResult = {
  picks: ClassicPick[];
  /** How many of each member's ratings matched a catalog show (0 = popularity prior only). */
  matched: Record<string, number>;
};

/** Same normalization as the Python matcher: lowercase, & -> and, drop punctuation and a leading "the". */
export function normTitle(s: string): string {
  return s
    .toLowerCase()
    .replace(/&/g, "and")
    .replace(/\(.*?\)/g, "")
    .replace(/[^a-z0-9 ]+/g, " ")
    .trim()
    .replace(/^the /, "")
    .replace(/\s+/g, " ")
    .trim();
}

export function buildIndex(catalog: Catalog): Map<string, number> {
  const index = new Map<string, number>();
  catalog.shows.forEach((s, i) => index.set(normTitle(s.name), i));
  return index;
}

/** Solve A x = y for a small dense symmetric positive-definite system (Gaussian elimination, partial pivoting). */
export function solve(A: number[][], y: number[]): number[] {
  const n = y.length;
  const M = A.map((row, i) => [...row, y[i]]);
  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let r = col + 1; r < n; r++) if (Math.abs(M[r][col]) > Math.abs(M[pivot][col])) pivot = r;
    [M[col], M[pivot]] = [M[pivot], M[col]];
    for (let r = col + 1; r < n; r++) {
      const f = M[r][col] / M[col][col];
      for (let k = col; k <= n; k++) M[r][k] -= f * M[col][k];
    }
  }
  const x = new Array(n).fill(0);
  for (let r = n - 1; r >= 0; r--) {
    let s = M[r][n];
    for (let k = r + 1; k < n; k++) s -= M[r][k] * x[k];
    x[r] = s / M[r][r];
  }
  return x;
}

export type FoldIn = { bu: number; p: number[]; e: number[] };

/** Ridge regression of (r - mu - b_i) on [1, q_i]; engagement vector = centroid of rated shows' e_i. */
export function foldIn(catalog: Catalog, rated: { idx: number; rating: number }[]): FoldIn | null {
  if (rated.length === 0) return null;
  const d = catalog.dim;
  const n = d + 1;
  const XtX = Array.from({ length: n }, () => new Array(n).fill(0));
  const Xty = new Array(n).fill(0);
  const e = new Array(d).fill(0);
  for (const { idx, rating } of rated) {
    const s = catalog.shows[idx];
    const x = [1, ...s.q];
    const y = rating - catalog.mu - s.b;
    for (let i = 0; i < n; i++) {
      Xty[i] += x[i] * y;
      for (let j = 0; j < n; j++) XtX[i][j] += x[i] * x[j];
    }
    for (let k = 0; k < d; k++) e[k] += s.e[k] / rated.length;
  }
  for (let i = 0; i < n; i++) XtX[i][i] += i === 0 ? catalog.lambda * 0.1 : catalog.lambda;
  const w = solve(XtX, Xty);
  return { bu: w[0], p: w.slice(1), e };
}

const dot = (a: number[], b: number[]) => a.reduce((s, v, i) => s + v * b[i], 0);
const clampStars = (x: number) => Math.min(5, Math.max(1, x));

/** Ranking score and predicted stars for every catalog show. No ratings -> popularity prior. */
export function scoreAll(catalog: Catalog, fold: FoldIn | null): { rank: number[]; stars: number[] } {
  const stars = catalog.shows.map((s) => clampStars(catalog.mu + s.b + (fold ? fold.bu + dot(fold.p, s.q) : 0)));
  const rank = catalog.shows.map((s, i) => stars[i] + s.c + (fold ? dot(fold.e, s.e) : 0));
  return { rank, stars };
}

/**
 * Top-k shows for the club by the average member score (same as `aggregate(..., "average")` in groups.py),
 * excluding anything the club has already added or any member has rated.
 */
export function clubPicks(
  catalog: Catalog,
  members: MemberRatings[],
  excludeNames: string[] = [],
  k = 5,
): ClassicPicksResult {
  const index = buildIndex(catalog);
  const excluded = new Set<number>();
  for (const name of excludeNames) {
    const i = index.get(normTitle(name));
    if (i !== undefined) excluded.add(i);
  }
  const matched: Record<string, number> = {};
  const scored = members.map((m) => {
    const rated: { idx: number; rating: number }[] = [];
    for (const r of m.ratings) {
      const i = index.get(normTitle(r.name));
      if (i === undefined || !Number.isFinite(r.rating)) continue;
      rated.push({ idx: i, rating: clampStars(r.rating) });
      excluded.add(i);
    }
    matched[m.id] = rated.length;
    return { id: m.id, ...scoreAll(catalog, foldIn(catalog, rated)) };
  });
  if (scored.length === 0) return { picks: [], matched };

  const picks = catalog.shows
    .map((s, i) => {
      const ranks = scored.map((m) => m.rank[i]);
      const mean = ranks.reduce((a, b) => a + b, 0) / ranks.length;
      return { i, agg: mean, score: mean };
    })
    .filter((x) => !excluded.has(x.i))
    .sort((a, b) => b.agg - a.agg)
    .slice(0, k)
    .map(({ i, score }) => ({
      name: catalog.shows[i].name,
      year: catalog.shows[i].year,
      score: Math.round(score * 100) / 100,
      stars: Object.fromEntries(scored.map((m) => [m.id, Math.round(m.stars[i] * 10) / 10])),
    }));
  return { picks, matched };
}
