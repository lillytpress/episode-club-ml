# Videos

Recorded by the student. Upload links go in the top-level README under **Video Links**.

## Suggested outline: demo video (~3 min)
1. **Hook (15 s)**: "My friends and I run a TV club on Episode Club. Every month: what do we watch next?"
2. **The app (45 s)**: episodeclub.vercel.app → a club page → "What should we watch next?" (Claude Haiku
   picks, built before this course) → scroll to **From the vault: Classic TV picks** (new, ClubRec) → tap
   "Dig up classic picks" → each pick shows every member's predicted stars → "Add to club".
3. **What runs behind it (45 s)**: route → per-user rate limit + 10-min cache → fold-in of each member →
   least-misery top 5. Show `src/lib/clubrec/clubrec.ts` briefly.
4. **Results teaser (45 s)**: model-comparison figure + Claude comparison figure; one sentence each.
5. **Wrap (15 s)**: limitations (pre-2006 catalog) and what's next.

## Suggested outline: technical walkthrough (~5–7 min)
1. Problem and data: Netflix Prize → TV shows (season collapsing, manual exclusions), per-user temporal split.
2. Baselines: Popularity, Item-kNN, SVD-MF; Item-kNN is the one to beat.
3. ClubRec v1 → v2 story (`docs/figures/tuning_v1_single_head.png`): BPR on the rating output made ranking
   better but RMSE explode, because negatives include users' future shows. Fix: two heads, rating head
   detached in BPR, explicit L2. This is the most interesting moment of the project.
4. Tuning (8 configs), training curves and early stopping, ablation (which parts matter).
5. Error analysis: regression to the mean, cold-ish users, popularity bias, a failure case.
6. Clubs: random vs like-minded; average vs least misery (hit rate vs misery trade-off).
7. Claude: 3 prompt designs; catalog-match problem; hybrid = ML candidates + Claude explanations; cost/latency.
8. Production: caching (disk cache for evals, TTL cache in app), rate limiting (token buckets), retries,
   structured outputs, tests.
