# Videos

This folder holds the two required videos. Both are linked from the top-level README under **Video Links**.

| File | Length | Audience |
|---|---|---|
| `demo.mp4` | 3–5 min | non-specialist: what the project does and why it matters (no code) |
| `technical_walkthrough.mp4` | 5–10 min | ML engineer / grader: how it works, where the ML is, what was hard |

**File size:** GitHub rejects files over 100 MB. Export at 1080p (QuickTime: File → Export As → 1080p), or
compress with `ffmpeg -i in.mov -vcodec libx264 -crf 28 -preset slow -acodec aac out.mp4`. Also upload each
video somewhere it streams (YouTube unlisted, Google Drive, or Duke Box) and paste that link into the README
next to the file link.

## Outline: project demo (3–5 min, no code)
1. **Hook (30 s):** "My friends and I run a TV club. Every few weeks: what do we watch next?" Why it's hard:
   different tastes, and one person who hates the pick ruins it.
2. **The app (90 s):** episodeclub.vercel.app → a club page → Claude's "What should we watch next?" →
   scroll to **From the vault: Classic TV picks** (built for this project) → "Dig up classic picks" →
   each pick shows every member's predicted stars → "Add to club".
3. **The idea (45 s):** trained on 938k real TV ratings from Netflix Prize users; folds each club member in
   from their own ratings; picks the shows the whole club is most likely to enjoy (average of members). Use a
   simple diagram, not code.
4. **Results (60 s):** model-comparison figure (beats every baseline at ranking); Claude comparison figure
   (the hybrid, where the model proposes and Claude explains, did best; Claude alone suggests modern shows
   outside the catalog).
5. **Wrap (15–30 s):** limitation (catalog ends in 2005) and what's next.

## Outline: technical walkthrough (5–10 min)
1. **Problem and data:** Netflix Prize → TV shows (season collapsing, manual exclusions), k-core, per-user
   temporal split (`src/prepare_data.py`, `docs/data_card.md`).
2. **Baselines:** Popularity, Item-kNN, SVD-MF (`src/baselines.py`); Item-kNN is the one to beat.
3. **ClubRec v1 → v2 (the hardest part)** (`src/model.py`, `docs/figures/tuning_v1_single_head.png`): BPR on
   the rating output improved ranking but RMSE exploded, because sampled negatives include users' future
   shows. Fix: two heads, rating head detached inside BPR, separate L2 per head.
4. **Training and tuning:** 16 configs, training curves, early stopping (`src/train.py`,
   `src/run_experiments.py`); ablation shows the engagement head is essential and the MLP overfits, so the
   no-MLP variant was selected on validation.
5. **Error analysis:** regression to the mean, heavy vs light users, popularity bias, a genre-jump failure.
6. **Clubs:** random vs like-minded; average vs least misery (`src/groups.py`), with paired significance tests;
   why the app switched to average.
7. **Claude:** 3 prompt designs, catalog-match problem, hybrid; cost and latency (`src/claude_recs.py`).
8. **Production:** cached, rate-limited Claude client (`src/claude_client.py`); fold-in export and the
   TypeScript port, TTL cache, and token-bucket rate limiter in the app; unit tests.
