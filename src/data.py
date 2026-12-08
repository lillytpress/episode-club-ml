"""Load the processed TV ratings and build the arrays every model shares.

AI attribution: written with Claude Code (Claude Opus 5.5). See ATTRIBUTION.md.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
RELEVANT = 4.0  # a held-out show counts as a "good pick" if the user rated it >= 4 stars


@dataclass
class Dataset:
    ratings: pd.DataFrame
    shows: pd.DataFrame
    n_users: int
    n_shows: int
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    show_feats: np.ndarray  # (n_shows, f) side features for ClubRec

    def matrix(self, splits: tuple[str, ...] = ("train",)) -> sp.csr_matrix:
        df = self.ratings[self.ratings["split"].isin(splits)]
        return sp.csr_matrix((df["rating"].astype(np.float32), (df["user_idx"], df["show_idx"])),
                             shape=(self.n_users, self.n_shows))


def show_features(shows: pd.DataFrame) -> np.ndarray:
    """Side features known without looking at ratings: era (decade one-hot), normalized year, #season titles."""
    year = shows["year"].fillna(shows["year"].median()).to_numpy(dtype=np.float32)
    decades = np.clip(((year - 1950) // 10).astype(int), 0, 5)  # <=1950s ... 2000s
    onehot = np.eye(6, dtype=np.float32)[decades]
    year_z = ((year - year.mean()) / (year.std() + 1e-6))[:, None]
    n_titles = np.log1p(shows["n_titles"].fillna(1).to_numpy(dtype=np.float32))[:, None]
    n_titles = (n_titles - n_titles.mean()) / (n_titles.std() + 1e-6)
    return np.concatenate([onehot, year_z, n_titles], axis=1).astype(np.float32)


def load(path: Path = PROCESSED) -> Dataset:
    ratings = pd.read_parquet(path / "ratings.parquet")
    shows = pd.read_csv(path / "shows.csv").sort_values("show_idx").reset_index(drop=True)
    return Dataset(
        ratings=ratings,
        shows=shows,
        n_users=int(ratings["user_idx"].max()) + 1,
        n_shows=len(shows),
        train=ratings[ratings["split"] == "train"].reset_index(drop=True),
        val=ratings[ratings["split"] == "val"].reset_index(drop=True),
        test=ratings[ratings["split"] == "test"].reset_index(drop=True),
        show_feats=show_features(shows),
    )
