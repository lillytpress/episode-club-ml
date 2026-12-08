# Attribution

## Data
- **Netflix Prize dataset**: Netflix, Inc. (2006), released for the Netflix Prize competition. Obtained from
  the Internet Archive mirror `nf_prize_dataset.tar`. Used for non-commercial academic research. Only
  anonymous user ids, ratings, dates, and public title names are used.
- **TMDB**: posters and show lookups in Episode Club use the TMDB API. This product uses the TMDB API but is
  not endorsed or certified by TMDB.

## Pre-existing work (not part of this course's grade)
- **Episode Club** (`episode-club`, live at https://episodeclub.vercel.app) was built by me *before* ECE 386
  (first commit 2026-11-05): auth, clubs, episode tracking, reviews, the Claude-powered "What should we watch
  next?" feature (Claude Haiku 5.5, structured outputs), discussion questions, mixtapes, the per-club 60 s
  cooldown, and the saved-picks table. Its production watch-next prompt is reused verbatim as prompt design
  #1 ("app") in `src/claude_recs.py`.
- **New for this course** (in the `clubrec-classic-picks` branch of Episode Club): `src/lib/clubrec/*`
  (fold-in scoring, TTL cache, rate limiter, tests), the `classic-picks` API route, and the `ClassicPicks`
  component.

## Methods and libraries
- PyTorch, NumPy, pandas, SciPy, scikit-learn (k-means), matplotlib, Anthropic Python SDK, Pydantic.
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
| Claude evaluation | Wrote the cached, rate-limited client and the 3 prompt designs | Prompt #1 is my pre-existing production prompt; I decided to give the catalog and hybrid variants |
| Web app feature | Ported fold-in to TypeScript; wrote route, component, tests | Decided on the "From the vault" feature and its UX; reviewed the code before deploying |
| Docs | Drafted README, SETUP, data card, this file | Edited for accuracy; recorded the videos myself |
| Debugging | Found the `brotlicffi` / `httpx2` incompatibility behind `APIConnectionError` | — |

Every source file that the AI helped write has an `AI attribution:` line in its header docstring/comment.
All results in the README come from the scripts in this repo; numbers were not edited by hand.

### Verification
I re-ran the pipeline end-to-end from the committed processed data; unit tests for the app code
(`node --test src/lib/clubrec/*.test.ts`) pass; I read the generated code and the per-epoch logs in
`results/log_*.txt`.
