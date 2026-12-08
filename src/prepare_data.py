"""Build the TV-show ratings dataset from the Netflix Prize data.

Steps
1. Read movie_titles.txt and keep titles that are TV seasons / series sets.
2. Collapse seasons ("Friends: Season 1", "Friends: Season 2", ...) into one show.
3. Read only those titles' rating files; a user's show rating = mean of their season ratings,
   the show's date = the first date they rated any season.
4. Iterated k-core filter (shows >= MIN_SHOW_RATERS, users >= MIN_USER_SHOWS).
5. Per-user temporal split: latest 10% -> test, previous 10% -> val, rest -> train.

Usage: python -I src/prepare_data.py --raw data/raw/nf_prize_dataset.tar.gz --out data/processed

AI attribution: written with Claude Code (Claude Opus 5.5); title-parsing rules and split design
reviewed and adjusted by the student. See ATTRIBUTION.md.
"""
from __future__ import annotations

import argparse
import io
import json
import re
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

MIN_SHOW_RATERS = 50
MIN_USER_SHOWS = 10
SEED = 386

# A ": "-separated segment that marks a season/series release rather than part of the show's name.
SEASON_SEG = re.compile(
    r"(\bSeasons?\s+\d|\bComplete\b|\bSeries\s+\d|"
    r"\b(First|Second|Third|Fourth|Fifth|Sixth|Seventh|Eighth|Ninth|Tenth)\s+(Year|Season)\b|\bYear\s+\d)",
    re.I,
)
# Manually reviewed exclusions after printing every detected show (docs/data_card.md):
# anime (project scope is general TV) and non-series collections that matched "The Complete ...".
EXCLUDE = {
    # anime
    "Arjuna", "Betterman", "Case Closed", "Star Blazers", "Yu-Gi-Oh!",
    # music / film / sports / one-off collections, not TV series
    "Andy Warhol", "Ben Folds Five", "Bruce Springsteen", "Classic Sci-Fi Movies", "Devo", "Elvis",
    "Entertainer's Basketball Classic at Rucker Park", "Hopeless Pictures", "Jesus", "NBA Dynasty Series",
    "NFL: Pittsburgh Steelers", "Tenacious D", "The Artist", "The Best of Friends", "The Festival",
    "The Smiths", "Titanic", "WWE", "Denis Leary", "Basic Elements",
}
VOLUME_SEG = re.compile(r"^(Vol\.|Volume)\s*\d+|\bDisc\s+\d+", re.I)


def show_name(title: str) -> tuple[str | None, bool]:
    """Return (show name, has_season_marker) or (None, False) if the title isn't a TV release."""
    segs = [s.strip() for s in title.split(":")]
    for i in range(1, len(segs)):
        if SEASON_SEG.search(segs[i]):
            return ": ".join(segs[:i]).strip(), True
        if VOLUME_SEG.search(segs[i]):
            # A volume only counts if the same show also has a real season title (rules out "Kill Bill: Vol. 1").
            return ": ".join(segs[:i]).strip(), any(SEASON_SEG.search(s) for s in segs[i + 1:])
    return None, False


def load_titles(tf: tarfile.TarFile) -> pd.DataFrame:
    member = next(m for m in tf.getmembers() if m.name.endswith("movie_titles.txt"))
    raw = tf.extractfile(member).read().decode("latin-1")
    rows = []
    for line in raw.splitlines():
        mid, year, title = line.split(",", 2)
        rows.append((int(mid), None if year == "NULL" else int(year), title))
    return pd.DataFrame(rows, columns=["movie_id", "year", "title"])


def pick_tv(titles: pd.DataFrame) -> pd.DataFrame:
    parsed = titles["title"].map(show_name)
    titles = titles.assign(show=[p[0] for p in parsed], marked=[p[1] for p in parsed])
    titles = titles[titles["show"].notna()]
    # Keep a show only if at least one of its titles has a real season marker.
    good = titles.groupby("show")["marked"].transform("any")
    tv = titles[good & ~titles["show"].isin(EXCLUDE)].copy()
    tv["show"] = tv["show"].str.replace(r"\s+", " ", regex=True)
    return tv


def read_ratings(tf: tarfile.TarFile, movie_ids: set[int]) -> pd.DataFrame:
    """The outer archive holds training_set.tar, which holds mv_XXXXXXX.txt files."""
    inner_member = next(m for m in tf.getmembers() if m.name.endswith("training_set.tar"))
    inner = tarfile.open(fileobj=tf.extractfile(inner_member))
    frames = []
    for m in inner:
        name = Path(m.name).name
        if not name.startswith("mv_"):
            continue
        mid = int(name[3:10])
        if mid not in movie_ids:
            continue
        df = pd.read_csv(io.BytesIO(inner.extractfile(m).read()), skiprows=1, header=None,
                         names=["user", "rating", "date"], dtype={"user": np.int32, "rating": np.int8})
        df["movie_id"] = np.int32(mid)
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"])
    return out


def k_core(df: pd.DataFrame) -> pd.DataFrame:
    while True:
        n = len(df)
        df = df[df.groupby("show_id")["user"].transform("size") >= MIN_SHOW_RATERS]
        df = df[df.groupby("user")["show_id"].transform("size") >= MIN_USER_SHOWS]
        if len(df) == n:
            return df


def temporal_split(df: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    # Random tiebreak so shows rated on the same day are ordered fairly.
    df = df.assign(_tie=rng.random(len(df))).sort_values(["user", "date", "_tie"])
    rank = df.groupby("user").cumcount()
    n = df.groupby("user")["show_id"].transform("size")
    n_hold = np.maximum(1, np.round(0.1 * n)).astype(int)
    split = np.where(rank >= n - n_hold, "test", np.where(rank >= n - 2 * n_hold, "val", "train"))
    return df.drop(columns="_tie").assign(split=split)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", default="data/processed")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    with tarfile.open(args.raw, "r:gz") as tf:
        titles = load_titles(tf)
        tv = pick_tv(titles)
        print(f"{len(tv)} TV titles -> {tv['show'].nunique()} shows")
    with tarfile.open(args.raw, "r:gz") as tf:  # reopen: gzip streams can't seek back cheaply
        ratings = read_ratings(tf, set(tv["movie_id"]))
    print(f"{len(ratings):,} season-level ratings from {ratings['user'].nunique():,} users")

    ratings = ratings.merge(tv[["movie_id", "show"]], on="movie_id")
    shows = ratings.groupby(["user", "show"], as_index=False).agg(
        rating=("rating", "mean"), date=("date", "min"), n_seasons_rated=("movie_id", "nunique"))

    # Integer ids for shows; show metadata (earliest year, number of season titles on Netflix).
    meta = tv.groupby("show").agg(year=("year", "min"), n_titles=("movie_id", "nunique"),
                                  titles=("title", lambda s: " | ".join(sorted(s)[:6]))).reset_index()
    shows = shows.rename(columns={"show": "show_name"})
    name_to_id = {n: i for i, n in enumerate(sorted(shows["show_name"].unique()))}
    shows["show_id"] = shows["show_name"].map(name_to_id).astype(np.int32)

    shows = k_core(shows)
    # Re-index users and shows densely after filtering.
    uid = {u: i for i, u in enumerate(sorted(shows["user"].unique()))}
    sid_old = sorted(shows["show_id"].unique())
    sid = {s: i for i, s in enumerate(sid_old)}
    shows["user_idx"] = shows["user"].map(uid).astype(np.int32)
    shows["show_idx"] = shows["show_id"].map(sid).astype(np.int32)

    shows = temporal_split(shows)
    id_to_name = {v: k for k, v in name_to_id.items()}
    show_table = pd.DataFrame({"show_idx": range(len(sid_old)), "show_name": [id_to_name[s] for s in sid_old]})
    show_table = show_table.merge(meta, left_on="show_name", right_on="show", how="left").drop(columns="show")
    stats = shows.groupby("show_idx").agg(n_ratings=("rating", "size"), mean_rating=("rating", "mean"))
    show_table = show_table.join(stats, on="show_idx")

    cols = ["user_idx", "show_idx", "rating", "date", "n_seasons_rated", "split"]
    shows[cols].to_parquet(out / "ratings.parquet", index=False)
    show_table.to_csv(out / "shows.csv", index=False)
    summary = {
        "n_users": int(shows["user_idx"].nunique()),
        "n_shows": int(len(show_table)),
        "n_ratings": int(len(shows)),
        "density": float(len(shows) / (shows["user_idx"].nunique() * len(show_table))),
        "split_counts": shows["split"].value_counts().to_dict(),
        "rating_mean": float(shows["rating"].mean()),
        "date_range": [str(shows["date"].min().date()), str(shows["date"].max().date())],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
