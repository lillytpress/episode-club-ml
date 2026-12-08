# Setup

Tested on macOS (Apple Silicon), Python 3.13. Everything runs on CPU; a full reproduction takes about
1.5 hours (most of it hyperparameter tuning). No GPU is needed.

## 1. Environment

```bash
git clone <this repo> episode-club-ml && cd episode-club-ml
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> `brotli>=1.2` is pinned on purpose: with older Brotli builds (e.g. Anaconda's `brotlicffi 1.1`) the
> Anthropic SDK's HTTP layer fails with `Decompressor.decompress() got an unexpected keyword argument
> 'output_buffer_limit'`, which surfaces as a generic `APIConnectionError`.

## 2. Data (Netflix Prize, public)

The processed dataset (`data/processed/`, 3.7 MB) is committed, so you can skip to step 3.
To rebuild it from the raw data (697 MB download, about 20 s to process):

```bash
mkdir -p data/raw
curl -L -o data/raw/nf_prize_dataset.tar.gz \
  https://archive.org/download/nf_prize_dataset.tar/nf_prize_dataset.tar.gz
python -I src/prepare_data.py --raw data/raw/nf_prize_dataset.tar.gz --out data/processed
```

See `docs/data_card.md` for how TV series are detected and how seasons are collapsed into shows.

## 3. Experiments

Run from the `src/` directory (modules import each other by name):

```bash
cd src
python run_experiments.py --stage baselines   # ~10 s
python run_experiments.py --stage tune        # ~40 min, 8 two-head configs (resumable)
python run_experiments.py --stage final       # trains the selected config, saves models/clubrec.pt
python run_experiments.py --stage ablation    # ~15 min, 6 variants
python error_analysis.py
python groups.py                              # simulated clubs + group aggregation
python foldin.py                              # fold-in check + exports app/clubrec_shows.json
python claude_recs.py --n-clubs 40            # Claude Haiku 5.5, 3 prompt designs (needs API key, < $0.50)
python make_figures.py                        # docs/figures/*.png
```

`results/` holds every metric as JSON/CSV; `results/log_*.txt` are the console logs.

### Claude API key

`claude_recs.py` reads `ANTHROPIC_API_KEY` from the environment (or a local, git-ignored `.env`).
Responses are cached in `results/claude_cache/` (committed), so **re-running the evaluation without a
key reproduces the reported numbers from the cache** with zero API calls.

## 4. Notebook

`notebooks/results_walkthrough.ipynb` loads `results/` and walks through every table and figure
(no training). Open it with `jupyter lab notebooks/`.

## 5. Web app (Episode Club)

Episode Club is a separate Next.js app (it predates this course): https://episodeclub.vercel.app.
This project adds the **"From the vault: Classic TV picks"** section to each club page:

- `src/lib/clubrec/clubrec.ts`: TypeScript port of the fold-in + least-misery scoring
- `src/lib/clubrec/clubrec_shows.json`: show parameters exported by `src/foldin.py`
- `src/lib/clubrec/limits.ts`: TTL cache + per-user token-bucket rate limiter
- `src/app/api/clubs/[clubId]/classic-picks/route.ts`: authenticated API route
- `src/components/ClassicPicks.tsx`: UI

To update the model in the app after retraining: copy `app/clubrec_shows.json` to
`episode-club/src/lib/clubrec/clubrec_shows.json`. App tests: `node --test src/lib/clubrec/*.test.ts`.
