"""Inspect the deployed ClubRec model: where its personalization lives, and how fast inference is.

1. Parameter norms per head. With strong L2 on the rating head, the rating factors (p_u, q_i) shrink
   toward zero, so predicted stars are ~ mu + b_u + b_i, and the engagement vectors (e_u, e_i) carry
   the personalization. Also reports how much each part varies across shows for a typical user.
2. Inference latency on CPU: (a) the trained model scoring the full catalog for a batch of users, and
   (b) what the web app does per request: fold in each member of a 5-person club from their ratings,
   then the average-aggregated top 5 (Python reference of the TypeScript route).

    python src/inspect_model.py      # -> docs/results/model_inspection.json

AI attribution: written with Claude Code (Claude Opus 5.5). See ATTRIBUTION.md.
"""
from __future__ import annotations

import json
import time

import numpy as np
import torch

from data import ROOT, load
from foldin import fold_in_scores
from groups import load_clubrec
from parity_fixture import club_picks, load_app_params


def norms(emb: torch.nn.Embedding) -> dict:
    n = emb.weight.detach().float().norm(dim=1)
    return {"mean": round(float(n.mean()), 4), "median": round(float(n.median()), 4)}


def timed(fn, repeats: int) -> float:
    """Median wall time in milliseconds."""
    fn()  # warm-up
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1e3)
    return round(float(np.median(times)), 3)


def main():
    torch.set_num_threads(1)
    ds = load()
    model = load_clubrec(ds)

    out = {"norms": {"rating_user_p": norms(model.user_emb), "rating_show_q": norms(model.show_emb),
                     "engagement_user_e": norms(model.eng_user), "engagement_show_e": norms(model.eng_show)}}

    # Spread across shows of each score component, averaged over 1,000 users.
    users = torch.arange(1000)
    with torch.no_grad():
        dot_rating = model.user_emb(users) @ model.show_emb.weight.float().T
        dot_eng = model.eng_user(users) @ model.eng_show.weight.float().T
    out["std_across_shows"] = {
        "show_bias_b_i": round(float(model.show_bias.weight.detach().float().std()), 4),
        "rating_dot_pq": float(f"{float(dot_rating.std(dim=1).mean()):.3g}"),
        "engagement_dot_e": round(float(dot_eng.std(dim=1).mean()), 4),
    }

    batch = torch.arange(256)
    with torch.no_grad():
        ms_batch = timed(lambda: model.score_all(batch), repeats=20)
    P, _, lam = load_app_params(ROOT / "models" / "clubrec_shows.json")
    hist = ds.ratings[ds.ratings["split"].isin(["train", "val"])]
    groups = list(hist.groupby("user_idx"))[:5]
    members = [(g["show_idx"].to_numpy(), g["rating"].to_numpy(dtype=np.float64)) for _, g in groups]
    out["latency_cpu_1_thread"] = {
        "trained_model_full_catalog_256_users_ms": ms_batch,
        "trained_model_users_per_sec": round(256 / (ms_batch / 1e3)),
        "foldin_one_member_ms": timed(lambda: fold_in_scores(P, *members[0], lam=lam), repeats=200),
        "club_of_5_foldin_plus_group_top5_ms": timed(lambda: club_picks(P, lam, members), repeats=200),
        "n_shows": int(ds.n_shows), "dim": int(P["q"].shape[1]),
    }
    print(json.dumps(out, indent=2))
    (ROOT / "docs" / "results" / "model_inspection.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
