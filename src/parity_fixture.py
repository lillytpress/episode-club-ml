"""Python reference picks for a few real clubs, used to check the TypeScript port in Episode Club.

Reads the exact file the app ships (models/clubrec_shows.json), folds in each member with `foldin.py`, ranks
unseen shows by the average member score (`groups.aggregate(..., "average")`), and writes the expected
top-5 picks and per-member predicted stars to src/app/parity_fixture.json. Episode Club's
src/lib/clubrec/clubrec.test.ts loads a copy of that file and asserts `clubPicks()` returns the same picks.

    python src/parity_fixture.py

AI attribution: written with Claude Code (Claude Opus 5.5). See ATTRIBUTION.md.
"""
from __future__ import annotations

import json

import numpy as np

from data import ROOT, load
from foldin import fold_in_scores
from groups import aggregate

CLUB_SIZES = (3, 4, 5)  # one club of each size
K = 5


def load_app_params(path) -> tuple[dict, list[str], float]:
    cat = json.loads(path.read_text())
    P = {"mu": cat["mu"], "b": np.array([s["b"] for s in cat["shows"]]), "c": np.array([s["c"] for s in cat["shows"]]),
         "q": np.array([s["q"] for s in cat["shows"]]), "e": np.array([s["e"] for s in cat["shows"]])}
    return P, [s["name"] for s in cat["shows"]], cat["lambda"]


def club_picks(P: dict, lam: float, members: list[tuple[np.ndarray, np.ndarray]]) -> tuple[list[int], np.ndarray]:
    """Average-aggregated top-K over shows no member has rated. Returns (show indices, stars[member, show])."""
    scored = [fold_in_scores(P, shows, np.clip(r, 1, 5), lam) for shows, r in members]
    rank = np.stack([s[0] for s in scored])
    stars = np.stack([s[1] for s in scored])
    agg = aggregate(rank, "average").copy()
    agg[np.concatenate([shows for shows, _ in members])] = -np.inf
    return list(np.argsort(-agg, kind="stable")[:K]), stars


def main():
    ds = load()
    P, names, lam = load_app_params(ROOT / "models" / "clubrec_shows.json")
    hist = ds.ratings[ds.ratings["split"].isin(["train", "val"])]
    by_user = {u: (g["show_idx"].to_numpy(), g["rating"].to_numpy(dtype=np.float64)) for u, g in hist.groupby("user_idx")}
    rng = np.random.default_rng(386)
    pool = [u for u, (s, _) in by_user.items() if 15 <= len(s) <= 60]
    clubs = []
    for size in CLUB_SIZES:
        users = [int(u) for u in rng.choice(pool, size=size, replace=False)]
        members = [by_user[u] for u in users]
        picks, stars = club_picks(P, lam, members)
        clubs.append({
            "members": [{"id": f"u{u}", "ratings": [{"name": names[s], "year": None, "rating": float(r)}
                                                     for s, r in zip(*by_user[u])]} for u in users],
            "expected": [names[i] for i in picks],
            "stars": [[round(float(stars[m, i]), 1) for m in range(len(users))] for i in picks],
        })
        print(f"club of {size}: {clubs[-1]['expected']}")
    out = ROOT / "src" / "app" / "parity_fixture.json"
    out.write_text(json.dumps({"lambda": lam, "k": K, "clubs": clubs}))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
