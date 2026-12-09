"""Render every figure in docs/figures/ from docs/results/*.json (run after the experiments).

    python src/make_figures.py

AI attribution: written with Claude Code (Claude Opus 5.5). See ATTRIBUTION.md.
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from data import ROOT

RES, FIG = ROOT / "docs" / "results", ROOT / "docs" / "figures"
BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
GRAY, INK, MUTED, GRID = "#b4b2aa", "#0b0b0b", "#52514e", "#e6e5e0"

plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb",
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left", "legend.frameon": False,
})


def j(name):
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else None


def hbar(ax, labels, values, highlight=None, fmt="{:.3f}", color=None):
    colors = [color or (BLUE if (highlight and highlight(l)) else GRAY) for l in labels]
    y = range(len(labels))
    ax.barh(y, values, color=colors, height=0.6, edgecolor="#fcfcfb", linewidth=2)
    ax.set_yticks(list(y), labels)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    for i, v in enumerate(values):
        ax.text(v, i, " " + fmt.format(v), va="center", fontsize=9, color=INK)
    ax.set_xlim(0, max(values) * 1.22)


def training_curves():
    final = j("final_selected.json") or j("final.json")
    if not final:
        return
    h = pd.DataFrame(final["history"])
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    axes[0].plot(h["epoch"], h["loss"], color=BLUE, lw=2, label="total loss")
    axes[0].plot(h["epoch"], h["train_mse_loss"], color=ORANGE, lw=2, label="MSE part")
    axes[0].plot(h["epoch"], h["train_bpr_loss"], color=AQUA, lw=2, label="BPR part")
    axes[0].set(title="Training loss", xlabel="epoch")
    axes[0].legend()
    axes[1].plot(h["epoch"], h["train_rmse"], color=BLUE, lw=2, marker="o", ms=4, label="train")
    axes[1].plot(h["epoch"], h["val_rmse"], color=ORANGE, lw=2, marker="o", ms=4, label="validation")
    axes[1].set(title="RMSE (lower is better)", xlabel="epoch")
    axes[1].legend()
    axes[2].plot(h["epoch"], h["val_ndcg@10"], color=BLUE, lw=2, marker="o", ms=4)
    best = h.loc[h["val_ndcg@10"].idxmax()]
    axes[2].axvline(best["epoch"], color=MUTED, lw=1, ls="--")
    axes[2].annotate(f"early-stopping checkpoint\nepoch {int(best['epoch'])}, NDCG {best['val_ndcg@10']:.3f}",
                     (best["epoch"], best["val_ndcg@10"]), xytext=(8, -36), textcoords="offset points", fontsize=8.5, color=INK)
    axes[2].set(title="Validation NDCG@10 (higher is better)", xlabel="epoch")
    fig.suptitle(f"ClubRec training curves — config {final['winner']}", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "training_curves.png", dpi=160)
    plt.close(fig)


def tuning():
    t = j("tuning.json")
    if not t:
        return
    winner = max(t, key=lambda k: t[k]["val_ndcg@10"])
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1.2, 1]})
    for name, r in t.items():
        h = pd.DataFrame(r["history"])
        is_w = name == winner
        axes[0].plot(h["epoch"], h["val_ndcg@10"], color=BLUE if is_w else GRAY, lw=2.2 if is_w else 1,
                     zorder=3 if is_w else 1, label=f"{name} (best)" if is_w else None)
    axes[0].set(title="Validation NDCG@10 per epoch, every config", xlabel="epoch")
    axes[0].legend(loc="lower right")
    names = sorted(t, key=lambda k: -t[k]["val_ndcg@10"])
    hbar(axes[1], names, [t[n]["val_ndcg@10"] for n in names], highlight=lambda l: l == winner)
    axes[1].set(title="Best validation NDCG@10 by config")
    fig.tight_layout()
    fig.savefig(FIG / "tuning.png", dpi=160)
    plt.close(fig)


def tuning_v1():
    t = j("tuning_v1_single_head.json")
    if not t:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
    focus = {"C_large_d128": BLUE, "G_heavy_bpr": ORANGE, "B_base_d64": AQUA}
    for name, r in t.items():
        h = pd.DataFrame(r["history"])
        c = focus.get(name, GRAY)
        kw = dict(color=c, lw=2 if name in focus else 1, zorder=3 if name in focus else 1,
                  label=name if name in focus else None)
        axes[0].plot(h["epoch"], h["val_ndcg@10"], **kw)
        axes[1].plot(h["epoch"], h["val_rmse"], **kw)
    axes[0].set(title="v1 single-head: validation NDCG@10 ↑", xlabel="epoch")
    axes[1].axhline(1.216, color=MUTED, lw=1, ls="--")
    axes[1].text(1, 1.226, "global-mean baseline", fontsize=8.5, color=MUTED)
    axes[1].set(title="v1 single-head: validation RMSE ↓ (calibration collapses)", xlabel="epoch")
    axes[0].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "tuning_v1_single_head.png", dpi=160)
    plt.close(fig)


def model_comparison():
    base, final = j("baselines.json"), j("final.json")
    if not (base and final):
        return
    rows = {k: v["test"] for k, v in base.items()}
    rows["ClubRec full"] = final["test"]
    sel = j("final_selected.json")
    if sel and sel.get("variant") != "full":
        rows[f"ClubRec selected ({sel['variant'].replace('_', ' ')})"] = sel["test"]
    labels = list(rows)
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.2))
    for ax, (m, title) in zip(axes, [("ndcg@10", "NDCG@10 ↑"), ("recall@10", "Recall@10 ↑"),
                                     ("hit@10", "HitRate@10 ↑"), ("rmse", "RMSE ↓")]):
        hbar(ax, labels, [rows[l][m] for l in labels], highlight=lambda l: "ClubRec" in l)
        ax.set_title(title)
        if ax is not axes[0]:
            ax.set_yticklabels([])
    fig.suptitle("Test set: ClubRec vs. baselines (403 TV shows, 35k test users)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "model_comparison.png", dpi=160)
    plt.close(fig)


def ablation():
    a = j("ablation.json")
    if not a:
        return
    labels = list(a)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.2))
    hbar(axes[0], labels, [a[l]["test"]["ndcg@10"] for l in labels], highlight=lambda l: l == "full")
    axes[0].set_title("Test NDCG@10 ↑")
    hbar(axes[1], labels, [a[l]["test"]["rmse"] for l in labels], highlight=lambda l: l == "full")
    axes[1].set_title("Test RMSE ↓")
    axes[1].set_yticklabels([])
    fig.suptitle("Ablation: remove one component at a time", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "ablation.png", dpi=160)
    plt.close(fig)


def groups():
    g = j("groups.json")
    if not g:
        return
    df = pd.DataFrame(g)
    df["label"] = df["model"] + " · " + df["method"].str.replace("_", " ")
    fig, axes = plt.subplots(2, 2, figsize=(13, 7))
    for col, kind in enumerate(["random", "like-minded"]):
        d = df[df["kind"] == kind].sort_values("member_hit", ascending=False)
        hbar(axes[0, col], d["label"].tolist(), d["member_hit"].tolist(), highlight=lambda l: l.startswith("ClubRec"))
        axes[0, col].set_title(f"{kind} clubs — member hit@10 ↑")
        d2 = d[d["misery"].notna()].sort_values("misery")
        hbar(axes[1, col], d2["label"].tolist(), d2["misery"].tolist(), highlight=lambda l: "least misery" in l, color=None)
        axes[1, col].set_title(f"{kind} clubs — misery@10 ↓ (a member rated a pick ≤ 2★)")
    fig.tight_layout()
    fig.savefig(FIG / "groups.png", dpi=160)
    plt.close(fig)


def claude():
    c = j("claude_eval.json")
    if not c:
        return
    df = pd.DataFrame(c["overall"]).sort_values("member_hit", ascending=False)
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.4))
    hl = lambda l: l.startswith("Claude")
    hbar(axes[0], df["system"].tolist(), df["member_hit"].tolist(), highlight=hl)
    axes[0].set_title("Member hit@10 ↑")
    hbar(axes[1], df["system"].tolist(), df["member_ndcg"].tolist(), highlight=hl)
    axes[1].set_title("Member NDCG@10 ↑")
    axes[1].set_yticklabels([])
    hbar(axes[2], df["system"].tolist(), df["in_catalog_rate"].tolist(), highlight=hl, fmt="{:.0%}")
    axes[2].set_title("Picks that exist in the catalog")
    axes[2].set_yticklabels([])
    fig.suptitle(f"Claude Haiku 5.5 (blue) vs. ML recommenders (gray) on the same {c['n_clubs']} clubs",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "claude_comparison.png", dpi=160)
    plt.close(fig)


def errors():
    e = j("error_analysis.json")
    if not e:
        return
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.4))
    ua = pd.DataFrame(e["by_user_activity"])
    hbar(axes[0], [f"{b} train ratings" for b in ua["user_activity"]], ua["rmse"].tolist(), color=BLUE)
    axes[0].set_title("Test RMSE by user activity")
    tr = pd.DataFrame(e["by_true_rating"])
    axes[1].plot([1, 5], [1, 5], color=GRAY, lw=1, ls="--", label="perfect")
    axes[1].plot(tr["true_star"], tr["mean_pred"], color=BLUE, lw=2, marker="o", ms=6, label="ClubRec mean prediction")
    axes[1].set(title="Regression to the mean", xlabel="true rating (stars)", ylabel="mean predicted")
    axes[1].legend()
    hb = pd.DataFrame(e["hit10_by_user_activity"])
    hbar(axes[2], [f"{b} train ratings" for b in hb["bucket"]], hb["mean"].tolist(), color=BLUE)
    axes[2].set_title("Test HitRate@10 by user activity")
    fig.tight_layout()
    fig.savefig(FIG / "error_analysis.png", dpi=160)
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    for f in (training_curves, tuning, tuning_v1, model_comparison, ablation, groups, claude, errors):
        f()
    print("figures ->", FIG)


if __name__ == "__main__":
    main()
