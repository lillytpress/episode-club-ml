"""Error analysis for the final ClubRec model on the test split.

- Rating error by user activity, show popularity, and true star rating (does it regress to the mean?)
- Ranking quality (hit@10) by user activity
- Popularity bias: how popular are recommended shows vs. the shows users actually loved?
- Shows with the largest errors, and concrete failure cases (users with zero hits)

    python src/error_analysis.py

AI attribution: written with Claude Code (Claude Opus 5.5). See ATTRIBUTION.md.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch

from data import ROOT, RELEVANT, load
from groups import load_clubrec
from metrics import relevant_sets, topk_from_scores
from train import make_score_fn, predict_pairs


def bucket_table(df: pd.DataFrame, col: str, bins, labels) -> list[dict]:
    b = pd.cut(df[col], bins=bins, labels=labels)
    g = df.groupby(b, observed=True)
    out = g.apply(lambda x: pd.Series({
        "n": len(x), "rmse": float(np.sqrt(np.mean(x["err"] ** 2))), "mae": float(np.mean(np.abs(x["err"]))),
        "mean_bias": float(np.mean(x["err"]))}), include_groups=False).reset_index()
    out[col] = out[col].astype(str)
    return out.to_dict(orient="records")


def main():
    ds = load()
    model = load_clubrec(ds)
    dev = torch.device("cpu")
    test = ds.test.copy()
    test["pred"] = predict_pairs(model, test["user_idx"].to_numpy(), test["show_idx"].to_numpy(), dev)
    test["err"] = test["pred"] - test["rating"]
    n_train_user = ds.train.groupby("user_idx").size()
    n_train_show = ds.train.groupby("show_idx").size()
    test["user_activity"] = test["user_idx"].map(n_train_user).fillna(0)
    test["show_pop"] = test["show_idx"].map(n_train_show).fillna(0)
    test["true_star"] = test["rating"].round().clip(1, 5).astype(int)

    res = {
        "by_user_activity": bucket_table(test, "user_activity", [0, 10, 20, 40, 1e9], ["<=10", "11-20", "21-40", ">40"]),
        "by_show_popularity": bucket_table(test, "show_pop", [0, 200, 1000, 5000, 1e9], ["<=200", "201-1k", "1k-5k", ">5k"]),
        "by_true_rating": test.groupby("true_star").apply(lambda x: pd.Series({
            "n": len(x), "mean_pred": float(x["pred"].mean()), "rmse": float(np.sqrt(np.mean(x["err"] ** 2))),
            "mean_bias": float(x["err"].mean())}), include_groups=False).reset_index().to_dict(orient="records"),
    }

    # Ranking by user activity + popularity bias.
    seen = ds.matrix(("train", "val"))
    rel = relevant_sets(ds.test)
    users = np.array(sorted(rel))
    score = make_score_fn(model, dev)
    tops = np.concatenate([topk_from_scores(score(users[i:i + 2048]), seen, users[i:i + 2048]) for i in range(0, len(users), 2048)])
    hits = np.array([len(set(t) & rel[u]) > 0 for t, u in zip(tops, users)])
    act = n_train_user.reindex(users).fillna(0).to_numpy()
    hb = pd.cut(act, [0, 10, 20, 40, 1e9], labels=["<=10", "11-20", "21-40", ">40"])
    res["hit10_by_user_activity"] = (pd.DataFrame({"bucket": hb, "hit": hits}).groupby("bucket", observed=True)["hit"]
                                     .agg(["mean", "size"]).reset_index().astype({"bucket": str}).to_dict(orient="records"))
    pop_rank = n_train_show.reindex(range(ds.n_shows)).fillna(0).rank(pct=True).to_numpy()
    loved = ds.test[ds.test["rating"] >= RELEVANT]
    res["popularity_bias"] = {
        "mean_pop_percentile_recommended": float(pop_rank[tops].mean()),
        "mean_pop_percentile_loved_in_test": float(pop_rank[loved["show_idx"]].mean()),
        "share_recs_from_top10pct_shows": float((pop_rank[tops] >= 0.9).mean()),
        "share_loved_from_top10pct_shows": float((pop_rank[loved["show_idx"]] >= 0.9).mean()),
        "catalog_coverage@10": float(len(np.unique(tops)) / ds.n_shows),
    }
    rec_counts = pd.Series(tops.ravel()).value_counts()
    names = ds.shows.set_index("show_idx")["show_name"]
    res["most_recommended"] = [{"show": names[s], "share_of_users": float(c / len(users))} for s, c in rec_counts.head(10).items()]

    per_show = test.groupby("show_idx").agg(n=("err", "size"), mae=("err", lambda e: float(np.abs(e).mean())),
                                            bias=("err", "mean"), true_mean=("rating", "mean"))
    worst = per_show[per_show["n"] >= 50].sort_values("mae", ascending=False).head(10)
    res["worst_shows"] = [{"show": names[s], **{k: float(v) for k, v in r.items()}} for s, r in worst.iterrows()]

    # Failure cases: users with zero hits — what did they love vs what did we suggest?
    fails = []
    rng = np.random.default_rng(1)
    for i in rng.choice(np.where(~hits)[0], 5, replace=False):
        u = users[i]
        hist = ds.ratings[(ds.ratings["user_idx"] == u) & (ds.ratings["split"] != "test")].sort_values("rating", ascending=False)
        fails.append({"user_idx": int(u), "n_history": int(len(hist)),
                      "top_history": [f"{names[s]} ({r:.1f})" for s, r in zip(hist["show_idx"][:5], hist["rating"][:5])],
                      "loved_in_test": [names[s] for s in rel[u]],
                      "recommended": [names[s] for s in tops[i][:5]]})
    res["failure_cases"] = fails
    res["overall_hit@10"] = float(hits.mean())
    (ROOT / "docs" / "results" / "error_analysis.json").write_text(json.dumps(res, indent=2, default=float))
    print(json.dumps({k: res[k] for k in ("by_user_activity", "by_true_rating", "popularity_bias", "hit10_by_user_activity")}, indent=1, default=float))


if __name__ == "__main__":
    main()
