"""Paired significance test (ClubRec vs. each baseline) and the rating-vs-ranking trade-off.

1. Per-user NDCG@10 on the test split for ClubRec and the baselines, paired bootstrap over users.
2. Retrains the tuning config with the best *validation RMSE* (T1) and reports its test metrics, to show
   what ClubRec gives up on rating accuracy when selected for ranking.

    python src/significance.py

AI attribution: written with Claude Code (Claude Opus 5.5). See ATTRIBUTION.md.
"""
from __future__ import annotations

import json

import numpy as np
import torch

from baselines import ItemKNN, Popularity, SVDMF
from data import ROOT, load
from groups import load_clubrec
from metrics import paired_bootstrap_p, relevant_sets, topk_from_scores
from model import ClubRecConfig
from run_experiments import clubrec_eval
from train import make_score_fn, train_clubrec


def per_user_ndcg(score_fn, seen, rel, users, k=10):
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    tops = np.concatenate([topk_from_scores(score_fn(users[i:i + 2048]), seen, users[i:i + 2048], k)
                           for i in range(0, len(users), 2048)])
    out = np.empty(len(users))
    for j, (t, u) in enumerate(zip(tops, users)):
        h = np.array([s in rel[u] for s in t], dtype=float)
        out[j] = (h * disc).sum() / disc[: min(len(rel[u]), k)].sum()
    return out


def main():
    torch.set_num_threads(3)
    ds = load()
    seen = ds.matrix(("train", "val"))
    rel = relevant_sets(ds.test)
    users = np.array(sorted(rel))
    model = load_clubrec(ds)  # the selected (deployed) model
    R = ds.matrix(("train",))
    scores = {"ClubRec": per_user_ndcg(make_score_fn(model, torch.device("cpu")), seen, rel, users)}
    for cls in (ItemKNN, Popularity, SVDMF):
        m = cls().fit(R)
        scores[m.name] = per_user_ndcg(m.score, seen, rel, users)
    tests = {}
    for name, v in scores.items():
        if name == "ClubRec":
            continue
        diff, p = paired_bootstrap_p(scores["ClubRec"], v)
        tests[name] = {"clubrec_ndcg": float(scores["ClubRec"].mean()), "baseline_ndcg": float(v.mean()),
                       "diff": diff, "rel_improvement": diff / float(v.mean()), "p_value": p,
                       "share_users_clubrec_better": float((scores["ClubRec"] > v).mean()),
                       "share_users_baseline_better": float((scores["ClubRec"] < v).mean())}
    print(json.dumps(tests, indent=1))

    tune = json.loads((ROOT / "docs" / "results" / "tuning.json").read_text())
    best_rmse = min(tune, key=lambda k: tune[k]["val_rmse"])
    cfg = ClubRecConfig(**tune[best_rmse]["config"])
    print("retraining rating-optimal config", best_rmse, flush=True)
    m2, hist = train_clubrec(ds, cfg, torch.device("cpu"), verbose=False)
    rmse_variant = {"config_name": best_rmse, "config": cfg.to_dict(),
                    "val": clubrec_eval(ds, m2, torch.device("cpu"), "val"),
                    "test": clubrec_eval(ds, m2, torch.device("cpu"), "test")}
    print(json.dumps(rmse_variant["test"]))
    (ROOT / "docs" / "results" / "significance.json").write_text(json.dumps(
        {"paired_ndcg_tests_test_split": tests, "n_users": int(len(users)), "rating_optimal_variant": rmse_variant},
        indent=2))


if __name__ == "__main__":
    main()
