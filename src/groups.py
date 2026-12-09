"""Simulate friend-group "clubs" and evaluate group recommendation strategies.

Clubs are built from users who have at least one held-out show they loved (test rating >= 4):
- random clubs:      3-5 users drawn uniformly (mixed tastes, the hard case)
- like-minded clubs: 3-5 users from the same k-means cluster of ClubRec user embeddings

Each member's model scores (for ClubRec, the ranking score s = r_hat + e_hat) are aggregated into one list:
- average:       mean member score (maximizes total predicted enjoyment)
- least misery:  min member score (the unhappiest member decides)
- borda:         sum of per-member rank points (rank-based compromise)
Shows any member already rated (train + val) are excluded: the club wants something new.

Group metrics on held-out test ratings (per club, then averaged):
- member hit@10:       fraction of members with >= 1 loved show (>= 4 stars) in the club's top 10
- member ndcg@10:      mean of members' NDCG@10 against their own loved shows
- all-satisfied@10:    1 if every member has a hit (strict fairness)
- misery@10:           fraction of clubs whose top 10 includes a show some member rated <= 2 stars

    python src/groups.py               # reuses docs/results/clubs.json; add --new-clubs to rebuild it

AI attribution: written with Claude Code (Claude Opus 5.5). See ATTRIBUTION.md.
"""
from __future__ import annotations

import json
import sys
from typing import Callable

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans

from baselines import ItemKNN, Popularity
from data import ROOT, Dataset, RELEVANT, load
from metrics import bootstrap_ci, paired_bootstrap_p
from model import ClubRec, ClubRecConfig

K = 10
NAMES = ["Ana", "Ben", "Cam", "Dee", "Eli"]


def load_clubrec(ds: Dataset) -> ClubRec:
    ck = torch.load(ROOT / "models" / "clubrec.pt", map_location="cpu")
    model = ClubRec(ck["n_users"], ck["n_shows"], torch.as_tensor(ds.show_feats), ck["mu"],
                    ClubRecConfig(**ck["config"]))
    model.load_state_dict(ck["state_dict"])
    return model.eval()


def make_clubs(ds: Dataset, model: ClubRec, n_each: int = 400, seed: int = 386) -> list[dict]:
    rng = np.random.default_rng(seed)
    loved = ds.test[ds.test["rating"] >= RELEVANT]["user_idx"].unique()
    eligible = np.sort(loved)
    clubs = []
    for c in range(n_each):
        size = int(rng.integers(3, 6))
        clubs.append({"club_id": f"R{c:03d}", "kind": "random",
                      "members": rng.choice(eligible, size, replace=False).tolist()})
    emb = model.user_emb.weight.detach().numpy()[eligible]
    if model.cfg.use_mlp:
        emb = np.concatenate([emb, model.user_emb_mlp.weight.detach().numpy()[eligible]], axis=1)
    labels = KMeans(n_clusters=40, n_init=4, random_state=seed).fit_predict(emb)
    by_cluster = {k: eligible[labels == k] for k in range(40)}
    big = [k for k, v in by_cluster.items() if len(v) >= 10]
    for c in range(n_each):
        size = int(rng.integers(3, 6))
        k = big[rng.integers(len(big))]
        clubs.append({"club_id": f"S{c:03d}", "kind": "like-minded",
                      "members": rng.choice(by_cluster[k], size, replace=False).tolist()})
    return clubs


# ── scoring ──────────────────────────────────────────────────────────

def clubrec_scorer(model: ClubRec) -> Callable[[np.ndarray], np.ndarray]:
    """Per-member ranking scores s(u, i) = r_hat + e_hat, unclamped (the app clips r_hat to 1-5 before adding
    e_hat, which rarely binds for this model)."""
    def score(members: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return model.score_all(torch.as_tensor(members, dtype=torch.long)).numpy()
    return score


def minmax_rows(x: np.ndarray) -> np.ndarray:
    lo, hi = x.min(1, keepdims=True), x.max(1, keepdims=True)
    return 1 + 4 * (x - lo) / (hi - lo + 1e-9)  # map each member's scores onto a 1-5 scale


def aggregate(scores: np.ndarray, method: str) -> np.ndarray:
    if method == "average":
        return scores.mean(0)
    if method == "least_misery":
        # Min, with the mean as a small tie-breaker so equal minimums prefer happier clubs.
        return scores.min(0) + 1e-3 * scores.mean(0)
    if method == "borda":
        ranks = scores.argsort(1).argsort(1)  # 0 = worst, n-1 = best for each member
        return ranks.sum(0).astype(float)
    raise ValueError(method)


def club_context(ds: Dataset):
    seen = ds.matrix(("train", "val")).tocsr()
    test = ds.test
    loved = test[test["rating"] >= RELEVANT].groupby("user_idx")["show_idx"].apply(set).to_dict()
    hated = test[test["rating"] <= 2].groupby("user_idx")["show_idx"].apply(set).to_dict()
    return seen, loved, hated


def club_seen(seen, members) -> np.ndarray:
    return np.unique(seen[members].indices)


def evaluate_list(top: list[int], members, loved, hated, k: int = K) -> dict:
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    hits, ndcgs = [], []
    for m in members:
        r = loved.get(m, set())
        h = np.array([s in r for s in top[:k]], dtype=float)
        hits.append(float(h.any()))
        ndcgs.append((h * disc[: len(h)]).sum() / disc[: min(len(r), k)].sum() if r else 0.0)
    misery = any(s in hated.get(m, set()) for m in members for s in top[:k])
    return {"member_hit": float(np.mean(hits)), "member_ndcg": float(np.mean(ndcgs)),
            "all_satisfied": float(all(hits)), "misery": float(misery)}


def topk_for_club(agg: np.ndarray, excluded: np.ndarray, k: int = K) -> list[int]:
    agg = agg.astype(float, copy=True)
    agg[excluded] = -np.inf
    return np.argsort(-agg)[:k].tolist()


def run_strategies(ds: Dataset, clubs: list[dict], scorers: dict, normalize: dict) -> pd.DataFrame:
    seen, loved, hated = club_context(ds)
    rows = []
    for club in clubs:
        members = np.array(club["members"])
        excluded = club_seen(seen, members)
        for model_name, scorer in scorers.items():
            S = scorer(members)
            if normalize.get(model_name):
                S = minmax_rows(S)
            methods = ["average", "least_misery", "borda"] if S.shape[0] > 1 and model_name != "Popularity" else ["average"]
            for method in methods:
                top = topk_for_club(aggregate(S, method), excluded)
                rows.append({"club_id": club["club_id"], "kind": club["kind"], "size": len(members),
                             "model": model_name, "method": method, **evaluate_list(top, members, loved, hated)})
    return pd.DataFrame(rows)


def individual_reference(ds: Dataset, clubs: list[dict], scorer) -> pd.DataFrame:
    """Upper-ish reference: each member gets their own personal top 10 (no compromise)."""
    seen, loved, hated = club_context(ds)
    rows = []
    for club in clubs:
        members = np.array(club["members"])
        S = scorer(members)
        excluded = club_seen(seen, members)
        res = [evaluate_list(topk_for_club(S[i], excluded), [m], loved, hated) for i, m in enumerate(members)]
        rows.append({"club_id": club["club_id"], "kind": club["kind"], "model": "ClubRec (personal lists)",
                     "method": "individual", "member_hit": np.mean([r["member_hit"] for r in res]),
                     "member_ndcg": np.mean([r["member_ndcg"] for r in res]),
                     "all_satisfied": float(all(r["member_hit"] for r in res)), "misery": np.nan})
    return pd.DataFrame(rows)


def main():
    ds = load()
    model = load_clubrec(ds)
    # The club roster is canonical once created (docs/results/clubs.json, committed), so every evaluation and the
    # Claude response cache refer to exactly the same clubs. Pass --new-clubs to regenerate it.
    path = ROOT / "docs" / "results" / "clubs.json"
    if path.exists() and "--new-clubs" not in sys.argv:
        clubs = json.loads(path.read_text())
    else:
        clubs = make_clubs(ds, model)
        path.write_text(json.dumps(clubs))
    R = ds.matrix(("train",))
    pop, knn = Popularity().fit(R), ItemKNN().fit(R)
    scorers = {"ClubRec": clubrec_scorer(model), "Item-kNN": knn.score, "Popularity": pop.score}
    df = run_strategies(ds, clubs, scorers, normalize={"Item-kNN": True})
    df = pd.concat([df, individual_reference(ds, clubs, clubrec_scorer(model))], ignore_index=True)
    df.to_csv(ROOT / "docs" / "results" / "groups_per_club.csv", index=False)
    summary = (df.groupby(["kind", "model", "method"])[["member_hit", "member_ndcg", "all_satisfied", "misery"]]
               .mean().round(4).reset_index())
    print(summary.to_string(index=False))
    (ROOT / "docs" / "results" / "groups.json").write_text(summary.to_json(orient="records", indent=2))
    # Average vs least misery for ClubRec: paired over the same clubs.
    tests = {}
    for kind in ("random", "like-minded"):
        d = df[(df["kind"] == kind) & (df["model"] == "ClubRec")].pivot(index="club_id", columns="method")
        tests[kind] = {}
        for metric in ("member_hit", "misery", "all_satisfied"):
            diff, p = paired_bootstrap_p(d[(metric, "least_misery")], d[(metric, "average")])
            tests[kind][metric] = {"least_misery_minus_average": diff, "p_value": p}
        tests[kind]["member_hit_ci"] = {m: bootstrap_ci(d[("member_hit", m)]) for m in ("average", "least_misery", "borda")}
    print(json.dumps(tests, indent=1))
    (ROOT / "docs" / "results" / "groups_tests.json").write_text(json.dumps(tests, indent=2))


if __name__ == "__main__":
    main()
