# Attribution

## Data
- **Netflix Prize dataset**: Netflix, Inc. (2006), released for the Netflix Prize competition (Bennett &
  Lanning, *The Netflix Prize*, KDD Cup 2007). Obtained from the Internet Archive mirror
  `nf_prize_dataset.tar`. Used for non-commercial academic research under the competition's terms. Only
  anonymous user ids, ratings, dates, and public title names are used.
- **TMDB**: posters and show lookups in Episode Club use the TMDB API. This product uses the TMDB API but is
  not endorsed or certified by TMDB.

## Project history
- **Episode Club** (https://episodeclub.vercel.app) is my app. I started it in Nov 2026, during the semester,
  as a personal project that I also planned to use as the deployed app for this final project. Core features
  built then (Nov 5–8, 2026): auth, clubs, episode tracking, reviews, the Claude Haiku "What should we watch
  next?" feature, discussion questions, and the per-club cooldown. Added later and unrelated to this project
  (Dec 7): Show Mixtapes, the finished/dropped shelf, and account deletion. Its production watch-next prompt is reused as
  prompt design #1 ("app") in `src/claude_recs.py`.
- **Built for this final project:** everything in this repo (data pipeline, baselines, ClubRec model,
  experiments, Claude evaluation), plus the Classic Picks feature in Episode Club (merged in PR #3: `src/lib/clubrec/*`, the
  `classic-picks` API route, the `ClassicPicks` component, and the section added to the club page). Copies of
  those files are in `src/app/episode-club-feature/`.

## Methods and libraries
- Python: PyTorch, NumPy, pandas, PyArrow, SciPy, scikit-learn (k-means), matplotlib, Anthropic Python SDK,
  Pydantic, Brotli, Jupyter / nbformat / nbconvert.
- Web app: Next.js, React, TypeScript, Tailwind CSS, Supabase (Postgres, Auth, row-level security), Zod,
  Anthropic TypeScript SDK, Vercel hosting.
- Model ideas from the literature, re-implemented from scratch:
  - Biased matrix factorization: Koren, Bell & Volinsky, *Matrix Factorization Techniques for Recommender
    Systems*, IEEE Computer 2009.
  - GMF + MLP branches: He et al., *Neural Collaborative Filtering*, WWW 2017.
  - BPR loss: Rendle et al., *BPR: Bayesian Personalized Ranking from Implicit Feedback*, UAI 2009.
  - PureSVD baseline: Cremonesi, Koren & Turrin, *Performance of Recommender Algorithms on Top-N
    Recommendation Tasks*, RecSys 2010.
  - Group aggregation (average, least misery, Borda): Masthoff, *Group Recommender Systems*, in the
    Recommender Systems Handbook, 2011.

## AI tool usage (detailed)

**Tool:** Claude Code (Anthropic's CLI agent), model Claude Opus 5.5, used throughout as a pair programmer.
**Runtime model being evaluated:** Claude Haiku 5.5 via the Anthropic API (it is the *subject* of the
comparison, not a development tool).

### What the AI did
| Area | AI contribution | My contribution / review |
|---|---|---|
| Plan | Drafted `docs/PLAN.md` from my rubric and project brief | Set scope, dataset choice (Netflix Prize, TV only), club framing, and the 3-prompt comparison |
| Data pipeline (`prepare_data.py`) | Wrote parsing, season collapsing, k-core, temporal split | Reviewed every detected show and decided the anime and non-series exclusion list; chose the per-user temporal split |
| Baselines (`baselines.py`) | Implemented Global mean, Popularity, Item-kNN, SVD-MF | Chose which baselines to include |
| Model (`model.py`, `train.py`) | Implemented ClubRec, training loop, early stopping | Diagnosed with the AI that v1's BPR-on-ratings broke calibration (round-1 curves) and chose the two-head fix; chose the regularization strategy |
| Experiments | Wrote tuning, ablation, error analysis, group simulation, figures | Picked the hyperparameter grid, the ablations, and the group metrics (misery@10, all-satisfied) |
| Model selection | Proposed the validation-only selection rule with an RMSE guard after the ablation showed the MLP branch overfits | Approved deploying the no-MLP variant |
| Rigor checks | Wrote paired bootstrap tests (`significance.py`), the equal-history fold-in comparison (`fairness_check.py`), and a Python vs TypeScript parity check | Required repeated audits of the whole repo against the course rubric before submission; the review they triggered found the group-scoring clamp bug, and I kept the corrected result even though it reversed the least-misery conclusion. Tested the deployed feature myself while signed in |
| Claude evaluation | Wrote the cached, rate-limited client and the 3 prompt designs | Prompt #1 is the app's production prompt, which I wrote for Episode Club's watch-next feature in Nov 2026, before starting this repo; I chose to add the catalog and hybrid variants |
| Web app feature | Ported fold-in to TypeScript; wrote route, component, tests | Decided on the "From the vault" feature and its UX; reviewed the code before deploying |
| Docs | Drafted README, SETUP, data card, this file | Edited for accuracy; recorded the videos myself |
| Debugging | Found the `brotlicffi` / `httpx2` incompatibility behind `APIConnectionError`, and the hotspot packet-size (MTU) problem behind failed GitHub pushes | When pushes of the model weights kept failing, I switched between Wi-Fi and my phone hotspot to test whether the network was the cause and tried the MTU fix on the hotspot myself; the pushes went through back on Wi-Fi |

Every source file that the AI helped write has an `AI attribution:` line in its header docstring/comment
(Python modules, scripts, the notebook generator and notebook, and the Episode Club feature files and tests).
All results in the README come from the scripts in this repo: tables are generated by `src/report_tables.py`
and README numbers are copied from those tables and the JSON files in `docs/results/`.

### What had to be fixed or reworked
- **v1 model design was wrong.** The first ClubRec put the BPR ranking loss on the rating output; round-1
  tuning showed val RMSE rising to 1.53 (worse than the global mean). Reworked into two heads with the rating
  head detached inside BPR (`model.py`).
- **Shared L2 didn't work.** One L2 strength for both heads (T1–T2) either hurt ranking or calibration; the
  regularization was split per head (`l2_emb` / `l2_eng`), worth +0.03 val NDCG (T3–T8).
- **The MLP branch overfit.** The ablation showed removing it improves NDCG and RMSE, so a validation-only
  selection rule was added (`run_experiments.py --stage select`) and the no-MLP variant was deployed.
- **Anthropic SDK connection failures.** Every call raised `APIConnectionError`; the cause was Anaconda's
  `brotlicffi` 1.1 being incompatible with the SDK's HTTP layer. Fixed with a project venv and `brotli>=1.2`.
- **MPS was slower than CPU** for this small embedding model, so training defaults to CPU.
- **Float16 weights changed downstream inputs.** Converting the saved models to float16 slightly changed the
  k-means clubs and the hybrid prompts, so a keyless replay missed the cache. Clubs were frozen in
  `docs/results/clubs.json`, the analyses and 24 hybrid prompts were re-run ($0.04), stale cache entries pruned, and
  the README re-synced to the new results.
- **Stale or wrong statements caught in review** and corrected: the direction of the heavy-user rating bias,
  the share of ≤ 2★ ratings, an out-of-date failure example, and the early-stopping epoch wording.
- **A second-pass code review (by Claude Code subagents I asked to audit the repo against the rubric) found
  real bugs, which were fixed and re-run:** the club simulation clamped ClubRec's *ranking* score to 1–5,
  which tied about 50 shows per member and differed from what the app ranks by (fixed in `groups.py`; §6–§7
  re-run, 120 hybrid prompts re-queried for $0.21); the "grounded reasons" metric used substring matching, so
  short titles like "V" or "ER" matched inside any word (now whole-word); the app route answered non-members
  with a 500 instead of a 404 and its cache key ignored newly added shows.
- **Least misery → average in the app.** With the corrected simulation, least misery was clearly worse than
  average and didn't reduce misery, so the deployed feature and the hybrid's candidate list switched to average.
- **TypeScript port:** Node's type-stripping mode rejected TypeScript parameter properties in `limits.ts`;
  rewritten with explicit fields. Python ↔ TypeScript agreement is now a committed unit test
  (`src/parity_fixture.py` + `src/app/episode-club-feature/clubrec.test.ts`).

### Verification
I re-ran the pipeline end-to-end from the committed processed data; unit tests for the app code
(`node --test src/app/episode-club-feature/*.test.ts`, and `npm run test:unit` in Episode Club) pass; I read the generated code and the per-epoch logs in
`docs/results/log_*.txt`.
