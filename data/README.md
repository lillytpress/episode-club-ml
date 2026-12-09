# data/

| Path | What it is |
|---|---|
| `processed/ratings.parquet` | 938,002 ratings: user, show, stars (mean over the seasons they rated), date, seasons rated, train/val/test split |
| `processed/shows.csv` | the 403 shows: id, name, year, the season titles collapsed into it, rating count, mean rating |
| `processed/summary.json` | dataset totals: users, shows, ratings, density, split sizes, mean rating, date range |
| `raw/` | not committed (697 MB): the Netflix Prize archive, downloaded as in [SETUP.md](../SETUP.md) step 2 |

**Data access script:** [`src/prepare_data.py`](../src/prepare_data.py) turns the raw archive into `processed/`:

```bash
mkdir -p data/raw
curl -L -o data/raw/nf_prize_dataset.tar.gz \
  https://archive.org/download/nf_prize_dataset.tar/nf_prize_dataset.tar.gz
python src/prepare_data.py --raw data/raw/nf_prize_dataset.tar.gz --out data/processed
```

Source and license: Netflix Prize dataset (2006), see [ATTRIBUTION.md](../ATTRIBUTION.md) and
[docs/data_card.md](../docs/data_card.md).
