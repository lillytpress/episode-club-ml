"""Run baselines, hyperparameter tuning, the final ClubRec model, and the ablation study.

    python src/run_experiments.py --stage all      # or: baselines | tune | final | ablation | select
    python src/run_experiments.py --stage tune --grid v1   # round 1 (v1 single-head) -> tuning_v1_single_head.json

Writes docs/results/*.json and models/clubrec.pt. Figures come from src/make_figures.py.
Selection uses validation only; the test split is touched once per model for the final table.

AI attribution: written with Claude Code (Claude Opus 5.5). See ATTRIBUTION.md.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace

import torch

from baselines import GlobalMean, Popularity, ItemKNN, SVDMF
from data import ROOT, load
from metrics import evaluate_ranking, rmse, mae
from model import ClubRecConfig
from train import make_score_fn, pick_device, predict_pairs, train_clubrec

RESULTS = ROOT / "docs" / "results"
MODELS = ROOT / "models"

# Round 1 (v1 single-head model; results kept in docs/results/tuning_v1_single_head.json). It revealed
# that BPR on the rating head destroys rating calibration and that weight decay does not stop
# memorization, which motivated the two-head design and explicit L2 below.
TUNING_GRID_V1 = {
    "A_small_d32":  dict(dim=32, mlp_hidden=64, dropout=0.2, lr=2e-3, weight_decay=1e-5, bpr_weight=0.5),
    "B_base_d64":   dict(dim=64, mlp_hidden=128, dropout=0.2, lr=2e-3, weight_decay=1e-5, bpr_weight=0.5),
    "C_large_d128": dict(dim=128, mlp_hidden=256, dropout=0.3, lr=2e-3, weight_decay=1e-5, bpr_weight=0.5),
    "D_wd_1e-2":    dict(dim=64, mlp_hidden=128, dropout=0.2, lr=2e-3, weight_decay=1e-2, bpr_weight=0.5),
    "H_wd_1e-1":    dict(dim=64, mlp_hidden=128, dropout=0.2, lr=2e-3, weight_decay=1e-1, bpr_weight=0.5),
    "E_no_dropout": dict(dim=64, mlp_hidden=128, dropout=0.0, lr=2e-3, weight_decay=1e-5, bpr_weight=0.5),
    "F_low_lr":     dict(dim=64, mlp_hidden=128, dropout=0.2, lr=5e-4, weight_decay=1e-5, bpr_weight=0.5),
    "G_heavy_bpr":  dict(dim=64, mlp_hidden=128, dropout=0.2, lr=2e-3, weight_decay=1e-5, bpr_weight=2.0),
}

# Round 2: final two-head architecture. Each is a full training run, selected on val NDCG@10.
# T1-T2 share one L2 strength for both heads; a quick check then showed the rating head needs much
# stronger L2 than the engagement head, so T3-T8 set them separately (l2_emb = rating, l2_eng = engagement).
_TH = dict(two_head=True, mlp_hidden=128, dropout=0.2, lr=2e-3, weight_decay=1e-5, patience=5)
_TH128 = {**_TH, "dim": 128, "mlp_hidden": 256}
TUNING_GRID = {
    "T1_d64_bpr0.5_l2.05":          {**_TH, "dim": 64, "bpr_weight": 0.5, "l2_emb": 0.05},
    "T2_d64_bpr2_l2.05":            {**_TH, "dim": 64, "bpr_weight": 2.0, "l2_emb": 0.05},
    "T3_d128_bpr2_l2r.2_l2e.005":   {**_TH128, "bpr_weight": 2.0, "l2_emb": 0.2, "l2_eng": 0.005},
    "T4_d128_bpr2_l2r.5_l2e.005":   {**_TH128, "bpr_weight": 2.0, "l2_emb": 0.5, "l2_eng": 0.005},
    "T5_d128_bpr2_l2r1_l2e.005":    {**_TH128, "bpr_weight": 2.0, "l2_emb": 1.0, "l2_eng": 0.005},
    "T6_d128_bpr5_l2r.5_l2e.005":   {**_TH128, "bpr_weight": 5.0, "l2_emb": 0.5, "l2_eng": 0.005},
    "T7_d128_bpr2_l2r.5_l2e.02":    {**_TH128, "bpr_weight": 2.0, "l2_emb": 0.5, "l2_eng": 0.02},
    "T8_d64_bpr2_l2r.5_l2e.005":    {**_TH, "dim": 64, "bpr_weight": 2.0, "l2_emb": 0.5, "l2_eng": 0.005},
}

ABLATIONS = {
    "full": {},
    "no_engagement_head_mse_only": dict(two_head=False, bpr_weight=0.0),
    "single_head_v1_bpr_on_ratings": dict(two_head=False),
    "no_mlp_branch": dict(use_mlp=False),
    "no_biases": dict(use_bias=False),
    "no_side_features": dict(use_side=False),
    "no_l2_regularization": dict(l2_emb=0.0, l2_eng=0.0),
}


def dump(name: str, obj) -> None:
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / name).write_text(json.dumps(obj, indent=2))


def load_json(name: str):
    return json.loads((RESULTS / name).read_text())


def eval_split(ds, predict, score, split: str) -> dict:
    """Rating + ranking metrics on val (seen = train) or test (seen = train + val)."""
    held = ds.val if split == "val" else ds.test
    seen = ds.matrix(("train",) if split == "val" else ("train", "val"))
    p = predict(held["user_idx"].to_numpy(), held["show_idx"].to_numpy())
    out = {"rmse": rmse(held["rating"], p), "mae": mae(held["rating"], p)}
    out.update(evaluate_ranking(score, seen, held, ds.n_shows))
    return out


def clubrec_eval(ds, model, device, split):
    return eval_split(ds, lambda u, s: predict_pairs(model, u, s, device), make_score_fn(model, device), split)


def stage_baselines(ds):
    R = ds.matrix(("train",))
    res = {}
    for cls in (GlobalMean, Popularity, ItemKNN, SVDMF):
        t0 = time.time()
        m = cls().fit(R)
        res[m.name] = {"val": eval_split(ds, m.predict, m.score, "val"),
                       "test": eval_split(ds, m.predict, m.score, "test"), "fit_sec": time.time() - t0}
        print(m.name, json.dumps(res[m.name]["test"]), flush=True)
    dump("baselines.json", res)


def stage_tune(ds, device, epochs, only=None, grid="v2"):
    """Runs each config not yet finished. With --only, runs just those (for parallel processes);
    every run is saved to docs/results/tuning_runs/<name>.json and merged into docs/results/tuning.json.
    grid="v1" runs round 1 (single-head, 25 epochs) into tuning_runs_v1/ -> tuning_v1_single_head.json."""
    if grid == "v1":
        configs, runs, out, epochs = TUNING_GRID_V1, RESULTS / "tuning_runs_v1", "tuning_v1_single_head.json", 25
    else:
        configs, runs, out = TUNING_GRID, RESULTS / "tuning_runs", "tuning.json"
    runs.mkdir(parents=True, exist_ok=True)
    for name, params in configs.items():
        if (only and name not in only) or (runs / f"{name}.json").exists():
            continue
        print(f"[tune] {name} {params}", flush=True)
        cfg = ClubRecConfig(**{**params, "epochs": epochs})
        _, hist = train_clubrec(ds, cfg, device)
        best = max(hist, key=lambda h: h["val_ndcg@10"])
        rec = {"config": cfg.to_dict(), "history": hist, "best_epoch": best["epoch"],
               "val_ndcg@10": best["val_ndcg@10"], "val_rmse": best["val_rmse"]}
        (runs / f"{name}.json").write_text(json.dumps(rec, indent=2))
    merged = {n: json.loads((runs / f"{n}.json").read_text()) for n in configs if (runs / f"{n}.json").exists()}
    if grid == "v1" and (RESULTS / out).exists():
        merged = {**load_json(out), **merged}  # keep committed round-1 runs that weren't re-run here
    if merged:  # never overwrite saved results with an empty merge
        dump(out, merged)
        winner = max(merged, key=lambda k: merged[k]["val_ndcg@10"])
        print("[tune] best so far:", winner, merged[winner]["val_ndcg@10"])


def best_config(epochs) -> tuple[ClubRecConfig, str]:
    tune = load_json("tuning.json")
    winner = max(tune, key=lambda k: tune[k]["val_ndcg@10"])
    cfg = ClubRecConfig(**{**tune[winner]["config"], "epochs": epochs})
    return cfg, winner


def save_model(model, cfg, ds, path) -> None:
    """Saves weights as float16 (half the size; metrics identical to 4 decimals) plus the config."""
    sd = {k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()}
    torch.save({"state_dict": sd, "config": cfg.to_dict(), "n_users": ds.n_users, "n_shows": ds.n_shows,
                "mu": float(model.mu), "note": "weights stored as float16"}, path)


def stage_final(ds, device, epochs):
    cfg, winner = best_config(epochs)
    print(f"[final] training {winner}: {cfg}", flush=True)
    model, hist = train_clubrec(ds, cfg, device, val_users=None)
    MODELS.mkdir(exist_ok=True)
    save_model(model, cfg, ds, MODELS / "clubrec.pt")
    res = {"winner": winner, "config": cfg.to_dict(), "history": hist,
           "val": clubrec_eval(ds, model, device, "val"), "test": clubrec_eval(ds, model, device, "test")}
    print("[final] test:", json.dumps(res["test"]))
    dump("final.json", res)


def stage_ablation(ds, device, epochs, only=None):
    cfg, _ = best_config(epochs)
    final = load_json("final.json")
    runs = RESULTS / "ablation_runs"
    runs.mkdir(parents=True, exist_ok=True)
    for name, change in ABLATIONS.items():
        if name == "full" or (only and name not in only) or (runs / f"{name}.json").exists():
            continue
        c = replace(cfg, **change)
        print(f"[ablation] {name}: {change}", flush=True)
        model, hist = train_clubrec(ds, c, device)
        rec = {"config": c.to_dict(), "history": hist,
               "val": clubrec_eval(ds, model, device, "val"), "test": clubrec_eval(ds, model, device, "test")}
        print(f"[ablation] {name} test:", json.dumps(rec["test"]), flush=True)
        (runs / f"{name}.json").write_text(json.dumps(rec, indent=2))
    res = {"full": {"config": final["config"], "val": final["val"], "test": final["test"]}}
    res.update({n: json.loads((runs / f"{n}.json").read_text()) for n in ABLATIONS
                if n != "full" and (runs / f"{n}.json").exists()})
    dump("ablation.json", res)


def stage_select(ds, device, epochs):
    """Model selection after the ablation, on validation only: the variant with the best val NDCG@10
    whose val RMSE is at most 0.02 worse than the full model's (a calibration guard: the app shows each
    member's predicted stars, so they must stay meaningful). Retrains it and saves it as models/clubrec.pt;
    the full model is kept as models/clubrec_full.pt."""
    ab = load_json("ablation.json")
    full_rmse = ab["full"]["val"]["rmse"]
    ok = {k: v for k, v in ab.items() if v["val"]["rmse"] <= full_rmse + 0.02}
    winner = max(ok, key=lambda k: ok[k]["val"]["ndcg@10"])
    print(f"[select] candidates: { {k: round(v['val']['ndcg@10'], 4) for k, v in ok.items()} } -> {winner}", flush=True)
    full_ck = MODELS / "clubrec.pt"
    if not (MODELS / "clubrec_full.pt").exists():
        full_ck.rename(MODELS / "clubrec_full.pt")
    if winner == "full":
        (MODELS / "clubrec.pt").write_bytes((MODELS / "clubrec_full.pt").read_bytes())
        res = {**load_json("final.json"), "variant": "full"}
    else:
        cfg, _ = best_config(epochs)
        cfg = replace(cfg, **ABLATIONS[winner])
        model, hist = train_clubrec(ds, cfg, device, val_users=None)
        save_model(model, cfg, ds, MODELS / "clubrec.pt")
        res = {"variant": winner, "winner": f"{load_json('final.json')['winner']} − {winner}",
               "config": cfg.to_dict(), "history": hist,
               "val": clubrec_eval(ds, model, device, "val"), "test": clubrec_eval(ds, model, device, "test")}
    res["selection_rule"] = "best val NDCG@10 among ablation variants with val RMSE <= full + 0.02"
    print("[select] test:", json.dumps(res["test"]))
    dump("final_selected.json", res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all", "baselines", "tune", "final", "ablation", "select"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--only", nargs="*", help="tune/ablation: run only these names")
    ap.add_argument("--grid", default="v2", choices=["v2", "v1"], help="tune: round 2 (two-head) or round 1 (v1)")
    ap.add_argument("--threads", type=int, default=0, help="torch threads (0 = default)")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    ds = load()
    device = pick_device()
    print(f"device={device} users={ds.n_users} shows={ds.n_shows} train={len(ds.train)} "
          f"val={len(ds.val)} test={len(ds.test)}", flush=True)
    if args.stage in ("all", "baselines"):
        stage_baselines(ds)
    if args.stage in ("all", "tune"):
        stage_tune(ds, device, args.epochs, args.only, args.grid)
    if args.stage in ("all", "final"):
        stage_final(ds, device, args.epochs)
    if args.stage in ("all", "ablation"):
        stage_ablation(ds, device, args.epochs, args.only)
    if args.stage in ("all", "select"):
        stage_select(ds, device, args.epochs)


if __name__ == "__main__":
    main()
