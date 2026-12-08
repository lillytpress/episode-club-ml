# What Should Our Club Watch Next?
### Group TV recommendations with a custom PyTorch model vs. Claude, deployed in Episode Club

ECE 386 (Intro to Applied ML) final project · Duke · Fall 2026

## What it Does

[Episode Club](https://episodeclub.vercel.app) is a web app where friends watch TV shows together like a
book club: they track episodes, rate and review them, and ask Claude Haiku "what should we watch next?".
(The app predates this course; see [ATTRIBUTION.md](ATTRIBUTION.md).)

This project asks whether **a recommender trained on real people's TV ratings beats an LLM** at
picking the club's next show, and how to combine several people's tastes fairly. It:

1. **Builds a TV dataset** from the public **Netflix Prize** data: 964 season DVDs collapsed into 403 TV shows,
   938k ratings from 43.7k users, split per user by time (predict each person's *next* shows).
2. **Trains ClubRec**, a custom two-head PyTorch recommender: a rating head (biases + matrix factorization
   + MLP with show features, trained with MSE) and an engagement head (trained with BPR). It is compared
   with 4 baselines using 7 metrics, 8+8 tuning runs, a 6-way ablation, and an error analysis.
3. **Simulates 800 friend-group "clubs"** of real users and compares group strategies
   (**average vs. least misery** vs. Borda).
4. **Benchmarks Claude Haiku 5.5** (the app's production model) on the same clubs with **3 prompt designs**:
   the production prompt, a catalog-constrained prompt, and a hybrid where ClubRec proposes and Claude re-ranks.
5. **Ships the model** in Episode Club as **"From the vault: Classic TV picks"**: a TypeScript port of
   ClubRec's fold-in and least-misery scoring behind an authenticated API route with caching and rate limiting.

## Quick Start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd src
python run_experiments.py --stage baselines     # 10 s, uses the committed processed data
python groups.py && python report_tables.py     # needs models/clubrec.pt (committed)
jupyter lab ../notebooks/results_walkthrough.ipynb
```

Full reproduction (data download, tuning, Claude evaluation): **[SETUP.md](SETUP.md)**.
Try the deployed feature: open a club at **https://episodeclub.vercel.app** → *From the vault*.

## Video Links

- Demo video: _TODO: add link_
- Technical walkthrough: _TODO: add link_

## Evaluation

RESULTS_PLACEHOLDER

## Repository structure

```
src/                 all code (data prep, models, training, evaluation, Claude client, figures)
  prepare_data.py    Netflix Prize → TV shows, k-core, temporal split
  model.py, train.py ClubRec (custom PyTorch) + training loop
  baselines.py       Global mean, Popularity, Item-kNN, SVD-MF
  run_experiments.py baselines / tuning / final / ablation stages
  error_analysis.py  error slices, popularity bias, failure cases
  groups.py          club simulation + average / least-misery / Borda
  claude_client.py   cached, rate-limited Anthropic client (structured outputs, retries, cost logging)
  claude_recs.py     Claude Haiku 5.5 × 3 prompt designs vs. ML on the same clubs
  foldin.py          fold-in for new users + export for the web app
  make_figures.py, report_tables.py
data/processed/      ratings.parquet, shows.csv, summary.json (raw data is downloaded, see SETUP.md)
models/              clubrec.pt (trained weights + config)
results/             every metric as JSON/CSV, Claude response cache, training logs
notebooks/           results_walkthrough.ipynb
docs/                figures/, data_card.md, PLAN.md, results_tables.md
app/                 clubrec_shows.json (model export used by Episode Club)
videos/              video outlines (links above)
```
