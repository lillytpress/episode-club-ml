# Project Plan — "What should our club watch next?"

> **Original plan, written before any experiments (drafted with Claude Code; see ATTRIBUTION.md).** Kept as a
> record of how the project started; the README describes what was built. Changes since: a two-head model
> (BPR moved to a separate engagement head), 16 tuning runs, 6 ablations, misery@10 / all-satisfied as group
> metrics, the Claude hybrid prompt, Classic Picks as its own API route rather than part of watch-next, and
> average (not least-misery) aggregation for the app and the hybrid's candidates, after least misery scored
> worse (README §6).

Deadline: Tue Dec 8, 11:59 PM ET. Live app: https://episodeclub.vercel.app

## Data
- **Netflix Prize** (public, archive.org mirror). 17,770 titles, 100M ratings (1–5 stars, 1998–2005).
- Filter to **TV series** by title patterns (`: Season 2`, `Series 1`, `The Complete …`, `Vol. 3`, …),
  then **collapse seasons/volumes into one show** (user's show rating = mean of their season ratings,
  date = first rating). Keep shows with ≥ 50 raters and users with ≥ 10 rated shows (iterated k-core).
- **Split: per-user temporal** — each user's latest 10% of shows → test, prior 10% → val, rest → train.
  This mimics "what will the club watch *next*" and prevents future leakage.

## Models
| Kind | Model |
|---|---|
| Baseline | Global mean, Popularity (Bayesian-avg rating × count), Item-kNN (cosine on train matrix), Biased MF via ALS-free SVD |
| **Custom PyTorch** | **ClubRec**: NeuMF-style hybrid — biased MF (GMF) branch + MLP branch over user/show embeddings + show side features (era, #seasons), trained with MSE + BPR ranking loss |
| LLM | Claude Haiku 5.5 (the app's model) with 3 prompt designs |

- **Regularization:** weight decay (L2), dropout in the MLP, early stopping on val NDCG.
- **Hyperparameter tuning:** ≥ 6 configs (embedding dim, lr, weight decay, dropout, BPR weight) on val.
- **Ablation:** −MLP branch, −biases, −side features, −BPR loss (MSE only).
- **Metrics:** RMSE, MAE (rating accuracy); Precision@10, Recall@10, NDCG@10, HitRate@10 (ranking,
  relevant = test show rated ≥ 4); catalog coverage.
- **Error analysis:** error by user activity bucket, show popularity bucket, rating level; worst shows;
  cold-ish users; popularity bias.

## Clubs (group recommendation)
- Simulate clubs of 3–5 test users: **random** clubs and **like-minded** clubs (k-means on embeddings).
- Aggregate per-member predicted scores: **average**, **least misery**, (+ Borda as extra).
- Group metrics: mean member NDCG@10, **min member** hit (fairness), group HitRate@10.

## Claude comparison (Haiku 5.5, 3 prompt designs)
1. **App prompt** — the production Episode Club prompt shape (free-text titles → fuzzy-matched to catalog).
2. **Catalog-constrained** — same data + candidate list of shows; must pick from it.
3. **Hybrid / re-rank** — ClubRec's top-30 for the club (least-misery) given to Claude to re-rank & explain.
- Production features in the Python client: on-disk response cache, token-bucket rate limiter,
  retries with backoff, structured outputs, cost/usage logging.

## Web app integration (Episode Club)
- Export ClubRec show embeddings → JSON; add "ML picks" (fold-in user vectors from club ratings,
  least-misery aggregation) + cache & rate-limit on the watch-next route.

## Deliverables
README (Title, What it Does, Quick Start, Video Links, Evaluation), SETUP.md, ATTRIBUTION.md,
src/, data/, models/, notebooks/, videos/, docs/, requirements.txt. AI-attribution comments in code.
Videos are recorded by the student.
