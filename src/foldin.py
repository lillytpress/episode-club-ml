"""Fold-in: score a *new* user (e.g. an Episode Club member) with ClubRec's frozen show parameters.

The web app can't retrain the network for every club, so for each member it fits a user vector from
their ratings, holding show parameters fixed:

    rating head:     r - mu - b_i  ~=  b_u + <p_u, q_i>        (ridge regression, closed form)
    engagement head: e_u = mean of e_i over the shows they rated (centroid)
    score(i)       = mu + b_i + b_u + <p_u, q_i> + <e_u, e_i> + c_i

The MLP branch is dropped (it needs a learned user embedding); the ablation shows how much it adds.
This file also exports the show parameters to JSON for the TypeScript port in Episode Club, and
evaluates the fold-in on test users to check it against the full model.

    python src/foldin.py                 # evaluate + export app/clubrec_shows.json

AI attribution: written with Claude Code (Claude Opus 5.5). See ATTRIBUTION.md.
"""
from __future__ import annotations

import json

import numpy as np

from data import ROOT, load
from groups import load_clubrec
from metrics import evaluate_ranking, rmse

LAMBDA = 5.0  # default ridge strength; main() replaces it with the best value on validation (20.0, results/foldin.json)


def show_params(model) -> dict:
    W = lambda e: e.weight.detach().numpy().astype(np.float64)
    p = {"mu": float(model.mu), "q": W(model.show_emb),
         "b": W(model.show_bias)[:, 0] if model.cfg.use_bias else np.zeros(model.show_emb.num_embeddings)}
    if model.cfg.two_head:
        p["e"], p["c"] = W(model.eng_show), W(model.eng_bias)[:, 0]
    return p


def fold_in_user(P: dict, shows: np.ndarray, ratings: np.ndarray, lam: float = LAMBDA):
    """Returns (b_u, p_u, e_u) for one user from their (show, rating) pairs."""
    q = P["q"][shows]
    X = np.hstack([np.ones((len(shows), 1)), q])
    y = ratings - P["mu"] - P["b"][shows]
    reg = lam * np.eye(X.shape[1])
    reg[0, 0] = lam * 0.1  # lighter penalty on the user bias
    w = np.linalg.solve(X.T @ X + reg, X.T @ y)
    e_u = P["e"][shows].mean(0) if "e" in P else None
    return w[0], w[1:], e_u


def fold_in_scores(P: dict, shows: np.ndarray, ratings: np.ndarray, lam: float = LAMBDA):
    """(rank scores, predicted stars) over the whole catalog."""
    b_u, p_u, e_u = fold_in_user(P, shows, ratings, lam)
    stars = np.clip(P["mu"] + P["b"] + b_u + P["q"] @ p_u, 1, 5)
    rank = stars + (P["e"] @ e_u + P["c"] if e_u is not None else 0)
    return rank, stars


def evaluate_foldin(ds, P, split: str, lam: float, max_users: int | None = None) -> dict:
    held = ds.val if split == "val" else ds.test
    hist_splits = ["train"] if split == "val" else ["train", "val"]
    hist = ds.ratings[ds.ratings["split"].isin(hist_splits)]
    by_user = {u: (g["show_idx"].to_numpy(), g["rating"].to_numpy(dtype=np.float64)) for u, g in hist.groupby("user_idx")}
    cache = {}

    def get(u):
        if u not in cache:
            cache[u] = fold_in_scores(P, *by_user[u], lam=lam)
        return cache[u]

    score = lambda users: np.stack([get(u)[0] for u in users])
    seen = ds.matrix(tuple(hist_splits))
    out = evaluate_ranking(score, seen, held, ds.n_shows, max_users=max_users)
    sample = held[held["user_idx"].isin(list(cache))] if max_users else held
    pred = np.array([get(u)[1][s] for u, s in zip(sample["user_idx"], sample["show_idx"])])
    out["rmse"] = rmse(sample["rating"], pred)
    return out


def export(ds, P, path):
    shows = ds.shows
    payload = {
        "source": "ClubRec trained on Netflix Prize TV ratings (ECE 386 final project)",
        "dim": int(P["q"].shape[1]), "mu": round(P["mu"], 4), "lambda": LAMBDA,
        "shows": [{"name": n, "year": None if np.isnan(y) else int(y),
                   "b": round(float(P["b"][i]), 4), "c": round(float(P["c"][i]), 4),
                   "q": [round(float(x), 4) for x in P["q"][i]], "e": [round(float(x), 4) for x in P["e"][i]]}
                  for i, (n, y) in enumerate(zip(shows["show_name"], shows["year"]))],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, separators=(",", ":")))
    print(f"exported {len(payload['shows'])} shows -> {path} ({path.stat().st_size / 1e3:.0f} KB)")


def main():
    global LAMBDA
    ds = load()
    model = load_clubrec(ds)
    P = show_params(model)
    sweep = {lam: evaluate_foldin(ds, P, "val", lam, max_users=5000) for lam in (1.0, 5.0, 20.0, 50.0)}
    for lam, r in sweep.items():
        print(f"lambda={lam:5.1f}  val ndcg@10={r['ndcg@10']:.4f} rmse={r['rmse']:.4f}")
    LAMBDA = max(sweep, key=lambda l: sweep[l]["ndcg@10"])
    test = evaluate_foldin(ds, P, "test", LAMBDA)
    print("fold-in test:", json.dumps(test))
    (ROOT / "results" / "foldin.json").write_text(json.dumps(
        {"lambda": LAMBDA, "val_sweep": {str(k): v for k, v in sweep.items()}, "test": test}, indent=2))
    export(ds, P, ROOT / "app" / "clubrec_shows.json")


if __name__ == "__main__":
    main()
