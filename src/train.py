"""Training loop for ClubRec (mini-batch AdamW, negative sampling, early stopping on val NDCG@10).

AI attribution: written with Claude Code (Claude Opus 5.5). See ATTRIBUTION.md.
"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch

from data import Dataset, RELEVANT
from metrics import evaluate_ranking, rmse, mae
from model import ClubRec, ClubRecConfig, loss_fn


def pick_device() -> torch.device:
    # Measured: on an Apple M-series laptop, CPU is ~3x faster than MPS for this small, embedding-heavy
    # model (4 s vs 12 s per epoch), so CPU is the default. CUDA is used if present.
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def predict_pairs(model: ClubRec, users: np.ndarray, shows: np.ndarray, device, batch: int = 65536) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(users), batch):
            u = torch.as_tensor(users[i:i + batch], device=device, dtype=torch.long)
            s = torch.as_tensor(shows[i:i + batch], device=device, dtype=torch.long)
            out.append(model(u, s).clamp(1, 5).cpu().numpy())
    return np.concatenate(out)


def make_score_fn(model: ClubRec, device):
    def score(users: np.ndarray) -> np.ndarray:
        model.eval()
        chunks = []
        for i in range(0, len(users), 256):  # 256 users x n_shows pairs per forward pass
            u = torch.as_tensor(users[i:i + 256], device=device, dtype=torch.long)
            chunks.append(model.score_all(u).cpu().numpy())
        return np.concatenate(chunks)
    return score


def train_clubrec(ds: Dataset, cfg: ClubRecConfig, device=None, val_users: int = 20000, seed: int = 386,
                  verbose: bool = True):
    """Returns (best model, history list of per-epoch dicts)."""
    device = device or pick_device()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr = ds.train
    u_all = torch.as_tensor(tr["user_idx"].to_numpy(), dtype=torch.long)
    s_all = torch.as_tensor(tr["show_idx"].to_numpy(), dtype=torch.long)
    r_all = torch.as_tensor(tr["rating"].to_numpy(), dtype=torch.float32)
    mu = float(r_all.mean())
    model = ClubRec(ds.n_users, ds.n_shows, torch.as_tensor(ds.show_feats), mu, cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    seen_train = ds.matrix(("train",))
    score_fn = make_score_fn(model, device)

    history, best, best_state, bad = [], -1.0, None, 0
    n = len(tr)
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        t0 = time.time()
        perm = torch.as_tensor(rng.permutation(n))
        tot, tot_mse, tot_bpr, nb = 0.0, 0.0, 0.0, 0
        for i in range(0, n, cfg.batch_size):
            idx = perm[i:i + cfg.batch_size]
            u, s, r = u_all[idx].to(device), s_all[idx].to(device), r_all[idx].to(device)
            # Uniform negatives (may occasionally hit a show the user rated): standard for BPR, cheap, unbiased.
            neg = torch.randint(0, ds.n_shows, (len(idx),), device=device)
            loss, m, b = loss_fn(model, u, s, r, neg, r >= RELEVANT, cfg.bpr_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item(); tot_mse += m.item(); tot_bpr += b.item(); nb += 1
        val_pred = predict_pairs(model, ds.val["user_idx"].to_numpy(), ds.val["show_idx"].to_numpy(), device)
        train_sample = tr.sample(min(len(tr), 200_000), random_state=0)
        train_pred = predict_pairs(model, train_sample["user_idx"].to_numpy(), train_sample["show_idx"].to_numpy(), device)
        rank = evaluate_ranking(score_fn, seen_train, ds.val, ds.n_shows, max_users=val_users)
        rec = {
            "epoch": epoch, "loss": tot / nb, "train_mse_loss": tot_mse / nb, "train_bpr_loss": tot_bpr / nb,
            "train_rmse": rmse(train_sample["rating"], train_pred),
            "val_rmse": rmse(ds.val["rating"], val_pred), "val_mae": mae(ds.val["rating"], val_pred),
            "val_ndcg@10": rank["ndcg@10"], "val_recall@10": rank["recall@10"], "sec": time.time() - t0,
        }
        history.append(rec)
        if verbose:
            print(f"  ep {epoch:2d} loss {rec['loss']:.4f} train_rmse {rec['train_rmse']:.4f} "
                  f"val_rmse {rec['val_rmse']:.4f} val_ndcg {rec['val_ndcg@10']:.4f} ({rec['sec']:.0f}s)", flush=True)
        if rec["val_ndcg@10"] > best:
            best, best_state, bad = rec["val_ndcg@10"], copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg.patience:
                if verbose:
                    print(f"  early stop at epoch {epoch} (best val NDCG {best:.4f})")
                break
    model.load_state_dict(best_state)
    return model, history
