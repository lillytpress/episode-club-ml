# src/app/: the model inside Episode Club

ClubRec runs in production in [Episode Club](https://episodeclub.vercel.app) as **"From the vault: Classic TV
picks"** on each club page. The Episode Club codebase is a separate repository, so the files written for this
project are mirrored here so graders can read and test them.

| File | What it is |
|---|---|
| `../../models/clubrec_shows.json` | the trained model exported by `src/foldin.py` (403 shows, 128-d; the app ships this exact file) |
| `parity_fixture.json` | Python reference picks for 3 real clubs, written by `src/parity_fixture.py` |
| `episode-club-feature/clubrec.ts` | TypeScript fold-in + average-score group ranking (port of `src/foldin.py` / `src/groups.py`) |
| `episode-club-feature/limits.ts` | 10-min TTL cache (keyed by club + hash of ratings and added shows) and per-user token-bucket rate limiter |
| `episode-club-feature/route.ts` | `GET /api/clubs/[clubId]/classic-picks` (in the app: `src/app/api/clubs/[clubId]/classic-picks/route.ts`) |
| `episode-club-feature/ClassicPicks.tsx` | UI component (in the app: `src/components/ClassicPicks.tsx`) |
| `episode-club-feature/*.test.ts` | unit tests, including a parity test: TypeScript picks and stars match Python on the fixture |

Run the tests (Node ≥ 23.6, which runs TypeScript directly):

```bash
node --test src/app/episode-club-feature/*.test.ts     # 10 tests
```

The two JSON files inside `episode-club-feature/` are symlinks (to `models/clubrec_shows.json` and `src/app/parity_fixture.json`), matching the app's
`src/lib/clubrec/` layout. `route.ts` and `ClassicPicks.tsx` import Episode Club modules (Supabase client, TMDB search), so they run only
inside the app. In the app they are tested by `npm run test:unit` (70 tests) and `npm run typecheck`.
