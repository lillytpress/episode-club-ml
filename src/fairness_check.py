"""Fair comparison for the fold-in: give the baselines the same train+val history at test time.

The fold-in builds each user's vector from train+val ratings, while the trained networks only saw train.
Here Item-kNN and Popularity are refit on train+val (show similarities/popularity from train+val, user
history = train+val), then scored on test with the same protocol.

    python src/fairness_check.py

AI attribution: written with Claude Code (Claude Opus 5.5). See ATTRIBUTION.md.
"""
import json

from baselines import ItemKNN, Popularity
from data import ROOT, load
from metrics import evaluate_ranking

ds = load()
R_tv = ds.matrix(("train", "val"))
out = {}
for cls in (ItemKNN, Popularity):
    m = cls().fit(R_tv)
    out[f"{m.name} (train+val history)"] = evaluate_ranking(m.score, R_tv, ds.test, ds.n_shows)
out["Fold-in ClubRec (train+val history)"] = json.loads((ROOT / "docs" / "results" / "foldin.json").read_text())["test"]
print(json.dumps(out, indent=1))
(ROOT / "docs" / "results" / "foldin_fairness.json").write_text(json.dumps(out, indent=2))
