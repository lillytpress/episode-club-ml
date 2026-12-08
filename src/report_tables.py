"""Generate Markdown result tables from results/*.json into docs/results_tables.md (pasted into README).

    python src/report_tables.py

AI attribution: written with Claude Code (Claude Opus 5.5). See ATTRIBUTION.md.
"""
from __future__ import annotations

import json

import pandas as pd

from data import ROOT

RES = ROOT / "results"


def j(name):
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else None


def table(df: pd.DataFrame, floatfmt: str = "{:.3f}", bold_best: dict | None = None) -> str:
    df = df.copy()
    best = {}
    for col, mode in (bold_best or {}).items():
        if col in df:
            best[col] = df[col].max() if mode == "max" else df[col].min()
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join([""] + cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for idx, row in df.iterrows():
        cells = []
        for c in df.columns:
            v = row[c]
            if isinstance(v, float):
                s = "—" if pd.isna(v) else floatfmt.format(v)
                if c in best and not pd.isna(v) and abs(v - best[c]) < 1e-12:
                    s = f"**{s}**"
            else:
                s = str(v)
            cells.append(s)
        lines.append("| " + " | ".join([str(idx)] + cells) + " |")
    return "\n".join(lines)


def main():
    out = []
    base, final = j("baselines.json"), j("final.json")
    if base and final:
        rows = {k: v["test"] for k, v in base.items()}
        rows["ClubRec, full (MLP + side features)"] = final["test"]
        sel = j("final_selected.json")
        if sel and sel.get("variant") != "full":
            rows[f"**ClubRec, selected ({sel['variant']})**"] = sel["test"]
        sig = j("significance.json")
        if sig and "rating_optimal_variant" in sig:
            rows[f"ClubRec, rating-optimal ({sig['rating_optimal_variant']['config_name']})"] = sig["rating_optimal_variant"]["test"]
        df = pd.DataFrame(rows).T[["rmse", "mae", "precision@10", "recall@10", "ndcg@10", "hit@10", "coverage"]]
        df.columns = ["RMSE ↓", "MAE ↓", "P@10 ↑", "R@10 ↑", "NDCG@10 ↑", "Hit@10 ↑", "Coverage"]
        out += ["### Test set: model comparison", "",
                table(df, bold_best={"RMSE ↓": "min", "MAE ↓": "min", "P@10 ↑": "max", "R@10 ↑": "max",
                                     "NDCG@10 ↑": "max", "Hit@10 ↑": "max"}), ""]

    t = j("tuning.json")
    if t:
        df = pd.DataFrame({k: {"dim": v["config"]["dim"], "BPR w": v["config"]["bpr_weight"],
                               "L2 rating": v["config"]["l2_emb"],
                               "L2 engage": v["config"].get("l2_eng") if v["config"].get("l2_eng") is not None else v["config"]["l2_emb"],
                               "lr": v["config"]["lr"], "best epoch": v["best_epoch"],
                               "val NDCG@10": v["val_ndcg@10"], "val RMSE": v["val_rmse"]} for k, v in t.items()}).T
        for c in ["dim", "best epoch"]:
            df[c] = df[c].astype(int).astype(str)
        for c in ["BPR w", "L2 rating", "L2 engage", "lr"]:
            df[c] = df[c].map(lambda x: f"{x:g}")
        df["val NDCG@10"] = df["val NDCG@10"].astype(float)
        df["val RMSE"] = df["val RMSE"].astype(float)
        out += ["### Hyperparameter tuning (round 2, two-head; selected on val NDCG@10)", "",
                table(df, bold_best={"val NDCG@10": "max", "val RMSE": "min"}), ""]

    v1 = j("tuning_v1_single_head.json")
    if v1:
        df = pd.DataFrame({k: {"best epoch": str(v["best_epoch"]), "val NDCG@10": v["val_ndcg@10"],
                               "val RMSE at best": v["val_rmse"]} for k, v in v1.items()}).T
        df["val NDCG@10"] = df["val NDCG@10"].astype(float)
        df["val RMSE at best"] = df["val RMSE at best"].astype(float)
        out += ["### Round 1 (v1 single-head) exploration", "", table(df), ""]

    a = j("ablation.json")
    if a:
        df = pd.DataFrame({k: v["test"] for k, v in a.items()}).T[["rmse", "ndcg@10", "recall@10", "hit@10", "coverage"]]
        df["ΔNDCG vs full"] = df["ndcg@10"] - df.loc["full", "ndcg@10"]
        df.columns = ["RMSE ↓", "NDCG@10 ↑", "R@10 ↑", "Hit@10 ↑", "Coverage", "ΔNDCG vs full"]
        out += ["### Ablation (test set; each row retrains the selected config without one component)", "",
                table(df, floatfmt="{:+.3f}" if False else "{:.3f}"), ""]

    g = j("groups.json")
    if g:
        df = pd.DataFrame(g)
        df["system"] = df["model"] + " · " + df["method"].str.replace("_", " ")
        piv = df.pivot_table(index="system", columns="kind", values=["member_hit", "member_ndcg", "misery"])
        piv.columns = [f"{m.replace('member_', '')} ({k})" for m, k in piv.columns]
        piv = piv.sort_values(piv.columns[0], ascending=False)
        out += ["### Clubs: group aggregation (400 random + 400 like-minded clubs, test set)", "",
                "hit = share of members with ≥ 1 loved show in the club's top 10; misery = share of clubs whose top 10 "
                "has a show some member rated ≤ 2★.", "", table(piv), ""]

    c = j("claude_eval.json")
    if c:
        df = pd.DataFrame(c["overall"]).set_index("system")
        cols = ["member_hit", "member_ndcg", "member_hit@3", "misery", "in_catalog_rate", "n_valid",
                "grounded_rate", "cost_usd", "latency_sec"]
        df = df[cols].sort_values("member_hit", ascending=False)
        df.columns = ["hit@10 ↑", "NDCG@10 ↑", "hit@3 ↑", "misery@10 ↓", "in catalog", "valid picks",
                      "grounded reasons", "$/club", "latency s"]
        out += [f"### Claude Haiku 5.5 vs. ML recommenders ({c['n_clubs']} clubs, identical metrics)", "",
                table(df, bold_best={"hit@10 ↑": "max", "NDCG@10 ↑": "max", "hit@3 ↑": "max"}), "",
                f"Claude responses: {c['totals_all_responses']['responses']}, total cost "
                f"${c['totals_all_responses']['cost_usd']:.2f} (summed from per-response usage stored in the cache).", ""]

    sig = j("significance.json")
    if sig:
        df = pd.DataFrame(sig["paired_ndcg_tests_test_split"]).T[["clubrec_ndcg", "baseline_ndcg", "rel_improvement", "p_value",
                                                                   "share_users_clubrec_better", "share_users_baseline_better"]]
        df.columns = ["ClubRec NDCG", "baseline NDCG", "rel. gain", "p (paired bootstrap)", "users ClubRec better", "users baseline better"]
        out += [f"### Paired significance (per-user NDCG@10, {sig['n_users']:,} test users; p = 0 means < 0.0002)", "", table(df), ""]

    fo = j("foldin.json")
    sel = j("final_selected.json") or final
    if fo and sel:
        df = pd.DataFrame({"ClubRec selected, trained embeddings (train-only history)": sel["test"], "Fold-in (what the app runs)": fo["test"]}).T
        df = df[["rmse", "ndcg@10", "recall@10", "hit@10"]]
        fair = j("foldin_fairness.json")
        if fair:
            for k, v in fair.items():
                if not k.startswith("Fold-in"):
                    df.loc[k] = [float("nan"), v["ndcg@10"], v["recall@10"], v["hit@10"]]
        out += ["### Fold-in used by the web app (test set)", "",
                "The fold-in uses each user's train+val ratings as history; the baselines marked \"train+val history\" "
                "get the same history for a fair comparison.", "", table(df), ""]

    (ROOT / "docs" / "results_tables.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
