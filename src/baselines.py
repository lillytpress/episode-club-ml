"""Non-neural baselines. Each exposes predict(users, shows) for RMSE and score(users) for ranking.

- GlobalMean:  every show gets the training mean (ranking is a random tie-break).
- Popularity:  Bayesian-average rating x log(#ratings); predicts the show's damped mean.
- ItemKNN:     cosine similarity between show rating vectors (mean-centered), top-50 neighbours.
- SVD-MF:      biased baseline + truncated SVD of the residual matrix (classic "PureSVD"-style MF).

AI attribution: written with Claude Code (Claude Opus 5.5). See ATTRIBUTION.md.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds


class GlobalMean:
    name = "Global mean"

    def fit(self, R: sp.csr_matrix):
        self.mu = R.data.mean()
        self.n_shows = R.shape[1]
        self.rng = np.random.default_rng(0)
        return self

    def predict(self, users, shows):
        return np.full(len(users), self.mu)

    def score(self, users):
        return self.rng.random((len(users), self.n_shows))


class Biases:
    """mu + b_u + b_i with damping; also the base for Popularity and SVD."""

    def fit(self, R: sp.csr_matrix, damp: float = 10.0):
        self.mu = R.data.mean()
        Rc = R.tocsc()
        cnt_i = np.diff(Rc.indptr)
        sum_i = np.asarray(Rc.sum(axis=0)).ravel()
        self.b_i = (sum_i - cnt_i * self.mu) / (cnt_i + damp)
        Rr = R.tocsr()
        cnt_u = np.diff(Rr.indptr)
        resid = Rr.data - self.mu - self.b_i[Rr.indices]
        sum_u = np.add.reduceat(resid, Rr.indptr[:-1]) * (cnt_u > 0)
        self.b_u = sum_u / (cnt_u + damp)
        self.cnt_i = cnt_i
        return self

    def predict(self, users, shows):
        return self.mu + self.b_u[users] + self.b_i[shows]


class Popularity(Biases):
    name = "Popularity"

    def score(self, users):
        s = (self.mu + self.b_i) * np.log1p(self.cnt_i)
        return np.tile(s, (len(users), 1))


class ItemKNN(Biases):
    name = "Item-kNN"

    def fit(self, R: sp.csr_matrix, k: int = 50, damp: float = 10.0):
        super().fit(R, damp)
        Rr = R.tocsr().astype(np.float32)
        resid = Rr.copy()
        resid.data = Rr.data - (self.mu + self.b_u[np.repeat(np.arange(R.shape[0]), np.diff(Rr.indptr))]
                                + self.b_i[Rr.indices])
        self.resid = resid
        X = resid.T.tocsr()  # shows x users
        norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel()) + 1e-8
        S = (X @ X.T).toarray() / np.outer(norms, norms)
        np.fill_diagonal(S, 0)
        # Keep only each show's top-k neighbours.
        idx = np.argpartition(-S, k, axis=1)[:, k:]
        np.put_along_axis(S, idx, 0, axis=1)
        self.S = S.astype(np.float32)
        self.binary = (Rr > 0).astype(np.float32)
        return self

    def predict(self, users, shows):
        out = np.empty(len(users))
        for start in range(0, len(users), 50_000):
            u, s = users[start:start + 50_000], shows[start:start + 50_000]
            num = np.asarray(self.resid[u].multiply(self.S[s]).sum(axis=1)).ravel()
            den = np.asarray(self.binary[u].multiply(np.abs(self.S[s])).sum(axis=1)).ravel() + 1e-3
            out[start:start + 50_000] = super().predict(u, s) + num / den
        return np.clip(out, 1, 5)

    def score(self, users):
        # Ranking score: neighbourhood support from shows the user rated (positive residual = liked).
        liked = self.binary[users].toarray() + np.maximum(self.resid[users].toarray(), 0)
        return liked @ self.S


class SVDMF(Biases):
    name = "SVD-MF"

    def fit(self, R: sp.csr_matrix, k: int = 64, damp: float = 10.0):
        super().fit(R, damp)
        Rr = R.tocsr().astype(np.float32)
        resid = Rr.copy()
        rows = np.repeat(np.arange(R.shape[0]), np.diff(Rr.indptr))
        resid.data = Rr.data - (self.mu + self.b_u[rows] + self.b_i[Rr.indices])
        U, s, Vt = svds(resid, k=k, random_state=0)  # fixed start vector: reproducible runs
        self.P = (U * np.sqrt(s)).astype(np.float32)
        self.Q = (Vt.T * np.sqrt(s)).astype(np.float32)
        # Ranking variant on the binary watch matrix (PureSVD): better for top-K than residuals.
        B = (Rr > 0).astype(np.float32)
        _, _, Vb = svds(B, k=k, random_state=0)
        self.Vb = Vb.astype(np.float32)
        self.B = B
        return self

    def predict(self, users, shows):
        return np.clip(super().predict(users, shows) + (self.P[users] * self.Q[shows]).sum(1), 1, 5)

    def score(self, users):
        return (self.B[users] @ self.Vb.T) @ self.Vb
