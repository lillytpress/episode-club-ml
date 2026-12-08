"""Rating and top-K ranking metrics.

Ranking protocol: for each evaluated user, score every show, remove shows the user already rated in
the "seen" splits (train, plus val when testing), take the top K, and compare against held-out shows
the user rated >= 4 stars.

AI attribution: written with Claude Code (Claude Opus 5.5). See ATTRIBUTION.md.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
import scipy.sparse as sp

from data import RELEVANT

K = 10


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    """Root mean squared error between true and predicted stars."""
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def mae(y: np.ndarray, p: np.ndarray) -> float:
    """Mean absolute error between true and predicted stars."""
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def relevant_sets(heldout: pd.DataFrame) -> dict[int, set[int]]:
    """user -> set of held-out shows they rated >= RELEVANT (4 stars)."""
    rel = heldout[heldout["rating"] >= RELEVANT]
    return rel.groupby("user_idx")["show_idx"].apply(set).to_dict()


def topk_from_scores(scores: np.ndarray, seen: sp.csr_matrix, users: np.ndarray, k: int = K) -> np.ndarray:
    """scores: (len(users), n_shows). Masks seen shows, returns (len(users), k) show indices."""
    scores = scores.astype(np.float32, copy=True)
    sub = seen[users]
    rows = np.repeat(np.arange(len(users)), np.diff(sub.indptr))
    scores[rows, sub.indices] = -np.inf
    part = np.argpartition(-scores, k, axis=1)[:, :k]
    order = np.take_along_axis(scores, part, axis=1).argsort(axis=1)[:, ::-1]
    return np.take_along_axis(part, order, axis=1)


def ranking_metrics(topk: np.ndarray, users: np.ndarray, rel: dict[int, set[int]], n_shows: int,
                    k: int = K) -> dict[str, float]:
    """Top-k metrics averaged over users (binary relevance):
    precision = hits / k; recall = hits / |relevant|; hit = 1 if any relevant show is in the top k;
    NDCG = sum of 1/log2(rank + 1) over hits, divided by the ideal value for min(|relevant|, k) hits;
    coverage = distinct shows recommended across all users / catalog size."""
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    prec, rec, ndcg, hit = [], [], [], []
    for row, u in zip(topk, users):
        r = rel[u]
        hits = np.array([s in r for s in row[:k]], dtype=float)
        prec.append(hits.sum() / k)
        rec.append(hits.sum() / len(r))
        ideal = discounts[: min(len(r), k)].sum()
        ndcg.append((hits * discounts).sum() / ideal)
        hit.append(float(hits.any()))
    return {
        f"precision@{k}": float(np.mean(prec)),
        f"recall@{k}": float(np.mean(rec)),
        f"ndcg@{k}": float(np.mean(ndcg)),
        f"hit@{k}": float(np.mean(hit)),
        "coverage": float(len(np.unique(topk)) / n_shows),
    }


def evaluate_ranking(score_fn: Callable[[np.ndarray], np.ndarray], seen: sp.csr_matrix,
                     heldout: pd.DataFrame, n_shows: int, k: int = K, max_users: int | None = None,
                     batch: int = 2048, seed: int = 0) -> dict[str, float]:
    """score_fn(users) -> (len(users), n_shows) scores."""
    rel = relevant_sets(heldout)
    users = np.array(sorted(rel))
    if max_users and len(users) > max_users:
        users = np.sort(np.random.default_rng(seed).choice(users, max_users, replace=False))
    tops = [topk_from_scores(score_fn(users[i:i + batch]), seen, users[i:i + batch], k)
            for i in range(0, len(users), batch)]
    out = ranking_metrics(np.concatenate(tops), users, rel, n_shows, k)
    out["n_eval_users"] = int(len(users))
    return out


def bootstrap_ci(values, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float, float]:
    """Mean and percentile bootstrap (1 - alpha) CI over independent units (e.g. clubs)."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    rng = np.random.default_rng(seed)
    means = rng.choice(v, (n_boot, len(v)), replace=True).mean(1)
    return float(v.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap_p(a, b, n_boot: int = 5000, seed: int = 0) -> tuple[float, float]:
    """Mean paired difference (a - b) and two-sided bootstrap p-value for H0: mean difference = 0."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    boots = rng.choice(d, (n_boot, len(d)), replace=True).mean(1)
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    return float(d.mean()), float(min(1.0, p))
