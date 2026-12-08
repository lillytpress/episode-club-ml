"""ClubRec: a custom two-head PyTorch recommender for TV shows.

Rating head — "how many stars would this user give the show?"
    r_hat(u, i) = mu + b_u + b_i                       (biases)
                + <p_u, q_i>                           (GMF / matrix-factorization branch)
                + MLP([p'_u ; q'_i ; f_i])             (MLP branch over embeddings + show side features)

Engagement head — "would this user pick this show at all?"
    e_hat(u, i) = <e_u, e_i> + c_i

Ranking score used for top-K:  s(u, i) = r_hat(u, i) + e_hat(u, i)

Loss = MSE(r_hat, r)                                              (rating head only)
     + lambda_bpr * BPR( s(u, watched) - s(u, random unwatched) )  (r_hat detached -> trains engagement only)
     + l2_emb * ||rating-head params in the batch||^2 + l2_eng * ||engagement-head params in the batch||^2

Why two heads: in v1 (single head, BPR applied to r_hat) the sampled negatives include each user's
*future* shows, so BPR pushed predicted ratings of unseen shows down. Ranking improved but RMSE exploded
(val RMSE 1.53, worse than the global mean). Detaching the rating head inside BPR keeps r_hat a
calibrated star rating (shown to each club member in the app) while the engagement head learns
what users choose to watch. `two_head=False` reproduces v1 for the ablation.

Regularization: per-batch L2 set separately per head (l2_emb, l2_eng), AdamW weight decay, dropout in the
MLP, early stopping on validation NDCG@10.

AI attribution: architecture designed by the student with Claude Code (Claude Opus 5.5) as a coding
assistant; see ATTRIBUTION.md.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ClubRecConfig:
    dim: int = 64
    mlp_hidden: int = 128
    dropout: float = 0.2
    lr: float = 2e-3
    weight_decay: float = 1e-5
    bpr_weight: float = 0.5
    l2_emb: float = 0.0  # explicit L2 on the embeddings/biases used in each batch (classic MF regularizer)
    l2_eng: float | None = None  # separate L2 for the engagement head (None -> same as l2_emb)
    batch_size: int = 4096
    epochs: int = 25
    patience: int = 4
    use_mlp: bool = True
    use_bias: bool = True
    use_side: bool = True
    two_head: bool = False  # default False so v1 (round-1 tuning) configs load unchanged

    def to_dict(self) -> dict:
        return asdict(self)


def _emb(n: int, d: int, std: float = 0.05) -> nn.Embedding:
    e = nn.Embedding(n, d)
    nn.init.normal_(e.weight, std=std) if std > 0 else nn.init.zeros_(e.weight)
    return e


class ClubRec(nn.Module):
    def __init__(self, n_users: int, n_shows: int, show_feats: torch.Tensor, mu: float, cfg: ClubRecConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.dim
        self.mu = nn.Parameter(torch.tensor(float(mu)), requires_grad=False)
        self.user_emb, self.show_emb = _emb(n_users, d), _emb(n_shows, d)
        if cfg.use_bias:
            self.user_bias, self.show_bias = _emb(n_users, 1, 0), _emb(n_shows, 1, 0)
        self.register_buffer("show_feats", show_feats)
        if cfg.use_mlp:
            self.user_emb_mlp, self.show_emb_mlp = _emb(n_users, d), _emb(n_shows, d)
            f = show_feats.shape[1] if cfg.use_side else 0
            h = cfg.mlp_hidden
            self.mlp = nn.Sequential(
                nn.Linear(2 * d + f, h), nn.ReLU(), nn.Dropout(cfg.dropout),
                nn.Linear(h, h // 2), nn.ReLU(), nn.Dropout(cfg.dropout),
                nn.Linear(h // 2, 1),
            )
        if cfg.two_head:
            self.eng_user, self.eng_show, self.eng_bias = _emb(n_users, d), _emb(n_shows, d), _emb(n_shows, 1, 0)

    def forward(self, users: torch.Tensor, shows: torch.Tensor) -> torch.Tensor:
        """Rating head: predicted stars for aligned (user, show) pairs."""
        out = self.mu + (self.user_emb(users) * self.show_emb(shows)).sum(-1)
        if self.cfg.use_bias:
            out = out + self.user_bias(users).squeeze(-1) + self.show_bias(shows).squeeze(-1)
        if self.cfg.use_mlp:
            parts = [self.user_emb_mlp(users), self.show_emb_mlp(shows)]
            if self.cfg.use_side:
                parts.append(self.show_feats[shows])
            out = out + self.mlp(torch.cat(parts, -1)).squeeze(-1)
        return out

    def engagement(self, users: torch.Tensor, shows: torch.Tensor) -> torch.Tensor:
        return (self.eng_user(users) * self.eng_show(shows)).sum(-1) + self.eng_bias(shows).squeeze(-1)

    def rank_score(self, users: torch.Tensor, shows: torch.Tensor) -> torch.Tensor:
        r = self.forward(users, shows)
        return r + self.engagement(users, shows) if self.cfg.two_head else r

    def _all_pairs(self, users: torch.Tensor):
        n_shows = self.show_emb.num_embeddings
        return users.repeat_interleave(n_shows), torch.arange(n_shows, device=users.device).repeat(len(users)), n_shows

    @torch.no_grad()
    def score_all(self, users: torch.Tensor) -> torch.Tensor:
        """(len(users), n_shows) ranking scores, used for top-K."""
        u, s, n = self._all_pairs(users)
        return self.rank_score(u, s).view(len(users), n)

    @torch.no_grad()
    def rating_all(self, users: torch.Tensor) -> torch.Tensor:
        """(len(users), n_shows) predicted star ratings (rating head only)."""
        u, s, n = self._all_pairs(users)
        return self.forward(u, s).clamp(1, 5).view(len(users), n)

    def l2_penalty(self, users: torch.Tensor, shows: torch.Tensor) -> torch.Tensor:
        """Mean squared norm of the user/show parameters touched by this batch."""
        terms = [self.user_emb(users), self.show_emb(shows)]
        if self.cfg.use_bias:
            terms += [self.user_bias(users), self.show_bias(shows)]
        if self.cfg.use_mlp:
            terms += [self.user_emb_mlp(users), self.show_emb_mlp(shows)]
        rating = sum(t.pow(2).sum(-1).mean() for t in terms)
        if not self.cfg.two_head:
            return rating
        l2_eng = self.cfg.l2_emb if self.cfg.l2_eng is None else self.cfg.l2_eng
        eng = self.eng_user(users).pow(2).sum(-1).mean() + self.eng_show(shows).pow(2).sum(-1).mean()
        # Returned already weighted relative to l2_emb, so loss_fn can multiply by l2_emb uniformly.
        return rating + (l2_eng / self.cfg.l2_emb) * eng if self.cfg.l2_emb > 0 else rating


def loss_fn(model: ClubRec, users, shows, ratings, neg_shows, liked_mask, bpr_weight: float):
    pred = model(users, shows)
    mse = F.mse_loss(pred, ratings)
    bpr = torch.zeros((), device=pred.device)
    if bpr_weight > 0 and model.cfg.two_head:
        # Every watched show is a positive; the rating head is detached so BPR only trains engagement.
        with torch.no_grad():
            neg_r = model(users, neg_shows)
        pos = pred.detach() + model.engagement(users, shows)
        neg = neg_r + model.engagement(users, neg_shows)
        bpr = -F.logsigmoid(pos - neg).mean()
    elif bpr_weight > 0 and liked_mask.any():
        # v1: BPR directly on the rating head, liked shows (>= 4 stars) as positives.
        pos = pred[liked_mask]
        neg = model(users[liked_mask], neg_shows[liked_mask])
        bpr = -F.logsigmoid(pos - neg).mean()
    loss = mse + bpr_weight * bpr
    if model.cfg.l2_emb > 0:
        loss = loss + model.cfg.l2_emb * model.l2_penalty(users, shows)
    if model.cfg.two_head and model.cfg.l2_emb == 0 and (model.cfg.l2_eng or 0) > 0:
        loss = loss + model.cfg.l2_eng * (model.eng_user(users).pow(2).sum(-1).mean()
                                          + model.eng_show(shows).pow(2).sum(-1).mean())
    return loss, mse.detach(), bpr.detach()
