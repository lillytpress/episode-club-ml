import { NextResponse, type NextRequest } from "next/server";
import { createClient } from "@/lib/supabase/server";
import { searchShows } from "@/lib/tmdb";
import { pickTmdbMatch } from "@/lib/watch-next";
import { clubPicks, type Catalog, type ClassicPick, type MemberRatings } from "@/lib/clubrec/clubrec";
import { hashKey, RateLimiter, TtlCache } from "@/lib/clubrec/limits";
import catalogJson from "@/lib/clubrec/clubrec_shows.json";

// GET /api/clubs/:clubId/classic-picks → ClubRec's "classic TV" picks for the club (average member score).
// The model (ECE 386 project) is a two-head PyTorch recommender trained on Netflix Prize TV ratings;
// each member is folded in from their ratings of catalog shows. No paid API calls.
// AI attribution: written with Claude Code (Claude Opus 5.5); see ATTRIBUTION.md in lillytpress/episode-club-ml.

const catalog = catalogJson as Catalog;
const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

type TasteData = {
  members: { id: string; name: string }[];
  shows: { tmdb_id: number; name: string; year: number | null; members: { id: string; avg_rating: number | null }[] }[];
};
export type ClassicPickWithPoster = ClassicPick & { tmdb_id: number | null; poster_path: string | null };
export type ClassicPicksPayload = { picks: ClassicPickWithPoster[]; matched: Record<string, number>; cached: boolean };

// Cache key hashes the club's ratings and added shows, so a new rating or added show changes the picks immediately.
const cache = new TtlCache<Omit<ClassicPicksPayload, "cached">>(10 * 60_000);
const limiter = new RateLimiter(10, 5); // per signed-in user: bursts of 5, then 10 per minute

const fail = (error: string, status: number, headers?: HeadersInit) => NextResponse.json({ error }, { status, headers });

export async function GET(_request: NextRequest, { params }: { params: Promise<{ clubId: string }> }) {
  const { clubId } = await params;
  if (!UUID_RE.test(clubId)) return fail("That club doesn't exist.", 404);

  const supabase = await createClient();
  const { data: claims } = await supabase.auth.getClaims();
  const userId = claims?.claims?.sub;
  if (!userId) return fail("Please sign in again.", 401);

  const wait = limiter.take(userId);
  if (wait > 0) return fail("Slow down a little. Try again in a few seconds.", 429, { "Retry-After": String(wait) });

  // RLS + is_club_member(): non-members get nothing back.
  const { data: taste, error } = await supabase.rpc("club_taste_data", { p_club_id: clubId });
  if (error) {
    console.error("[classic-picks] taste data:", error);
    return fail("Couldn't read the club's ratings. Try again?", 500);
  }
  if (!taste) return fail("You're not in that club.", 404); // the RPC returns NULL for non-members
  const data = taste as TasteData;

  const members: MemberRatings[] = data.members.map((m) => ({
    id: m.id,
    ratings: data.shows.flatMap((s) => {
      const r = s.members.find((x) => x.id === m.id)?.avg_rating;
      return r == null ? [] : [{ name: s.name, year: s.year, rating: Number(r) }];
    }),
  }));
  // Key on ratings AND the club's show list: adding a show changes what must be excluded.
  const key = `${clubId}:${hashKey(JSON.stringify({ members, shows: data.shows.map((s) => s.name) }))}`;
  const hit = cache.get(key);
  if (hit) return NextResponse.json({ ...hit, cached: true } satisfies ClassicPicksPayload);

  const { picks, matched } = clubPicks(catalog, members, data.shows.map((s) => s.name), 5);
  const withPosters = await Promise.all(
    picks.map(async (p) => {
      try {
        const match = pickTmdbMatch(await searchShows(p.name), p.name, null);
        return { ...p, tmdb_id: match?.id ?? null, poster_path: match?.poster_path ?? null };
      } catch (err) {
        console.error("[classic-picks] TMDB lookup failed for", p.name, err);
        return { ...p, tmdb_id: null, poster_path: null };
      }
    }),
  );
  const payload = { picks: withPosters, matched };
  cache.set(key, payload);
  return NextResponse.json({ ...payload, cached: false } satisfies ClassicPicksPayload);
}
