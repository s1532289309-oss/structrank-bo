"""Comprehensive baseline surrogates and evolutionary strategies for fair ultra-low-N benchmarking.

Includes:
  - `StdGP-UCB` (Seq, ESM-2, Multimodal): Exact Matérn-5/2 + linear GP with empirical Bayes LML.
  - `LogGP-UCB`: Log-transformed GP `log(y + 0.01)` with UCB.
  - `RankMLP-UCB`: Ensemble of pairwise-ranking PyTorch MLPs (margin/logistic ranking loss).
  - `DNN-Ens-TS`: Deep MLP ensemble with Thompson Sampling.
  - `Boost-Ens-TS`: Bootstrap ensemble of ExtraTrees/HistGBDT regressors with Thompson Sampling.
  - `AdaLead`: Adaptive greedy evolutionary search baseline (Sinai et al., 2020).
  - `ESM2-ZeroShot`, `ProteinMPNN-ZeroShot`, `Random`.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from sklearn.ensemble import ExtraTreesRegressor

from structrank_bo.acquisition.hidpp import select_topk_batch


def _standardize_targets(y: np.ndarray, log_transform: bool = False) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    if log_transform:
        y_shift = np.maximum(y - float(np.min(y)), 0.0)
        y = np.log(y_shift + 0.01)
    sd = float(np.std(y))
    if sd < 1e-10:
        return np.zeros_like(y)
    return (y - float(np.mean(y))) / sd


class StandardGPBaseline:
    """Exact Gaussian Process (linear + Matérn-5/2 + optional prior mean) with UCB acquisition."""

    def __init__(
        self,
        log_transform: bool = False,
        beta: float = 1.5,
        n_opt_steps: int = 35,
        lr: float = 0.08,
    ) -> None:
        self.log_transform = log_transform
        self.beta = beta
        self.n_opt_steps = n_opt_steps
        self.lr = lr

    def fit_and_select(
        self,
        X_all: np.ndarray,
        n_add_dims: int,
        Z_all: np.ndarray,
        train_idx: np.ndarray,
        y_train: np.ndarray,
        unseen_idx: np.ndarray,
        batch_size: int,
    ) -> np.ndarray:
        y_std = _standardize_targets(y_train, log_transform=self.log_transform)
        N = len(train_idx)
        n_add = max(1, min(n_add_dims, X_all.shape[1]))
        c_norm = max(float(n_add) / 20.0, 1.0)

        X_tr = torch.tensor(X_all[train_idx], dtype=torch.float64)
        X_add = X_tr[:, :n_add]
        Z_tr = torch.tensor(Z_all[train_idx], dtype=torch.float64)
        y_t = torch.tensor(y_std, dtype=torch.float64)

        b0 = nn.Parameter(torch.tensor(0.0, dtype=torch.float64))
        bz = nn.Parameter(torch.full((Z_tr.shape[1],), 0.15, dtype=torch.float64)) if Z_tr.shape[1] > 0 else None
        log_sa = nn.Parameter(torch.tensor(-0.5, dtype=torch.float64))
        log_se = nn.Parameter(torch.tensor(-0.2, dtype=torch.float64))
        log_ell = nn.Parameter(torch.tensor(0.3, dtype=torch.float64))
        log_sn = nn.Parameter(torch.tensor(-1.5, dtype=torch.float64))

        params = [b0, log_sa, log_se, log_ell, log_sn]
        if bz is not None:
            params.append(bz)
        opt = torch.optim.Adam(params, lr=self.lr)
        eye = torch.eye(N, dtype=torch.float64)
        dists = torch.cdist(X_tr, X_tr, p=2.0)

        best_val = -float("inf")
        best_p = [p.detach().clone() for p in params]

        for _ in range(self.n_opt_steps):
            opt.zero_grad()
            try:
                sa2 = torch.clamp(torch.exp(2.0 * log_sa), 1e-4, 16.0)
                se2 = torch.clamp(torch.exp(2.0 * log_se), 1e-4, 16.0)
                ell = torch.clamp(torch.exp(log_ell), 0.15, 25.0)
                sn2 = torch.clamp(torch.exp(2.0 * log_sn), 1e-4, 4.0)

                d = dists / ell
                s5 = 2.23606797749979 * d
                K = sa2 * (X_add @ X_add.T) / c_norm + se2 * (1.0 + s5 + (5.0 / 3.0) * d * d) * torch.exp(-s5)
                K = 0.5 * (K + K.T) + (sn2 + 1e-5) * eye
                L = torch.linalg.cholesky(K)

                m = b0.expand(N)
                if bz is not None:
                    m = m + Z_tr @ bz
                r = (y_t - m).unsqueeze(1)
                v = torch.linalg.solve_triangular(L, r, upper=False)
                lml = -0.5 * torch.sum(v * v) - torch.sum(torch.log(torch.diagonal(L)))
                reg = -0.5 * ((log_ell - 0.3) / 1.5).pow(2) - 0.5 * ((log_sn + 1.5) / 1.5).pow(2)
                if bz is not None:
                    reg = reg - 0.5 * (bz / 1.0).pow(2).sum()
                obj = lml + reg
                if not torch.isfinite(obj):
                    break
                val = float(obj.item())
                if val > best_val:
                    best_val = val
                    best_p = [p.detach().clone() for p in params]
                (-obj).backward()
                torch.nn.utils.clip_grad_norm_(params, 10.0)
                opt.step()
            except RuntimeError:
                break

        with torch.no_grad():
            for p, bp in zip(params, best_p):
                p.copy_(bp)
            sa2 = float(np.clip(np.exp(2.0 * log_sa.item()), 1e-4, 16.0))
            se2 = float(np.clip(np.exp(2.0 * log_se.item()), 1e-4, 16.0))
            ell = float(np.clip(np.exp(log_ell.item()), 0.15, 25.0))
            sn2 = float(np.clip(np.exp(2.0 * log_sn.item()), 1e-4, 4.0))
            b0_np = float(b0.item())
            bz_np = bz.cpu().numpy() if bz is not None else None

        X_tr_np = X_all[train_idx].astype(np.float64)
        X_add_np = X_tr_np[:, :n_add]
        tr_sq = np.sum(X_tr_np * X_tr_np, axis=1, keepdims=True)
        d2_tr = np.maximum(0.0, tr_sq + tr_sq.T - 2.0 * (X_tr_np @ X_tr_np.T)) / (ell * ell)
        d_tr = np.sqrt(d2_tr + 1e-12)
        s5_tr = 2.23606797749979 * d_tr
        K_tr = sa2 * (X_add_np @ X_add_np.T) / c_norm + se2 * (1.0 + s5_tr + (5.0 / 3.0) * d2_tr) * np.exp(-s5_tr)
        K_tr += (sn2 + 1e-5) * np.eye(N)
        L_np = np.linalg.cholesky(0.5 * (K_tr + K_tr.T))

        m_tr = np.full(N, b0_np, dtype=np.float64)
        if bz_np is not None:
            m_tr += Z_all[train_idx] @ bz_np
        alpha = cho_solve((L_np, True), y_std - m_tr)

        # Predict in chunks over unseen pool
        N_u = len(unseen_idx)
        ucb = np.empty(N_u, dtype=np.float64)
        for s in range(0, N_u, 4096):
            e = min(s + 4096, N_u)
            sub = unseen_idx[s:e]
            Xc = X_all[sub].astype(np.float64)
            K_xc = sa2 * (X_add_np @ Xc[:, :n_add].T) / c_norm
            c_sq = np.sum(Xc * Xc, axis=1, keepdims=True).T
            d2 = np.maximum(0.0, tr_sq + c_sq - 2.0 * (X_tr_np @ Xc.T)) / (ell * ell)
            d = np.sqrt(d2 + 1e-12)
            s5 = 2.23606797749979 * d
            K_xc += se2 * (1.0 + s5 + (5.0 / 3.0) * d2) * np.exp(-s5)

            mc = np.full(e - s, b0_np, dtype=np.float64)
            if bz_np is not None:
                mc += Z_all[sub] @ bz_np
            mu = mc + K_xc.T @ alpha
            V = solve_triangular(L_np, K_xc, lower=True)
            k_diag = sa2 * np.sum(Xc[:, :n_add] ** 2, axis=1) / c_norm + se2
            var = np.maximum(k_diag - np.sum(V * V, axis=0), 1e-10)
            ucb[s:e] = mu + self.beta * np.sqrt(var)

        order = np.argsort(-ucb)[: min(batch_size, N_u)]
        return unseen_idx[order]


class _SmallMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class NeuralEnsembleBaseline:
    """Supports both `DNN-Ens-TS` (MSE + Thompson Sampling) and `RankMLP-UCB` (Pairwise Ranking + UCB)."""

    def __init__(
        self,
        mode: str = "dnn_ts",  # 'dnn_ts' or 'rank_ucb'
        n_members: int = 5,
        hidden: int = 64,
        n_epochs: int = 80,
        beta: float = 1.5,
    ) -> None:
        self.mode = mode
        self.n_members = n_members
        self.hidden = hidden
        self.n_epochs = n_epochs
        self.beta = beta

    def fit_and_select(
        self,
        X_all: np.ndarray,
        Z_all: np.ndarray,
        train_idx: np.ndarray,
        y_train: np.ndarray,
        unseen_idx: np.ndarray,
        batch_size: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        # Concatenate X and any available priors
        if Z_all.shape[1] > 0:
            F_all = np.hstack([X_all.astype(np.float32), Z_all.astype(np.float32)])
        else:
            F_all = X_all.astype(np.float32)

        X_tr = F_all[train_idx]
        y_std = _standardize_targets(y_train)
        N, D = X_tr.shape

        # Precompute pairwise ranking indices if RankMLP
        if self.mode == "rank_ucb":
            y_raw = np.asarray(y_train, dtype=np.float64)
            span = max(float(np.max(y_raw) - np.min(y_raw)), 1e-8)
            eps = 1e-3 * span
            wi, lj = np.where(y_raw[:, None] > y_raw[None, :] + eps)
            win_t = torch.tensor(wi, dtype=torch.long)
            lose_t = torch.tensor(lj, dtype=torch.long)
        else:
            win_t = lose_t = None

        preds = np.zeros((self.n_members, len(unseen_idx)), dtype=np.float64)
        X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
        y_tr_t = torch.tensor(y_std, dtype=torch.float32)

        for m in range(self.n_members):
            torch.manual_seed(int(rng.integers(0, 2**31 - 1)))
            model = _SmallMLP(D, hidden=self.hidden)
            opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
            # Bootstrap weights for diversity
            boot_idx = rng.integers(0, N, size=N)
            Xb = X_tr_t[boot_idx]
            yb = y_tr_t[boot_idx]

            model.train()
            for _ in range(self.n_epochs):
                opt.zero_grad()
                if self.mode == "rank_ucb" and win_t is not None and win_t.numel() > 0:
                    scores = model(X_tr_t)
                    diff = scores[win_t] - scores[lose_t]
                    loss = torch.nn.functional.softplus(-diff).mean()
                else:
                    pred_b = model(Xb)
                    loss = torch.mean((pred_b - yb) ** 2)
                loss.backward()
                opt.step()

            model.eval()
            with torch.no_grad():
                for s in range(0, len(unseen_idx), 8192):
                    e = min(s + 8192, len(unseen_idx))
                    chunk = torch.tensor(F_all[unseen_idx[s:e]], dtype=torch.float32)
                    preds[m, s:e] = model(chunk).numpy().astype(np.float64)

        if self.mode == "rank_ucb":
            mu = preds.mean(axis=0)
            sd = preds.std(axis=0)
            sc = mu + self.beta * sd
            order = np.argsort(-sc)[: min(batch_size, len(unseen_idx))]
            return unseen_idx[order]

        # DNN-Ens-TS: draw each batch slot from a random ensemble member (slot 0 = ensemble mean)
        B = min(batch_size, len(unseen_idx))
        chosen_local = []
        used = np.zeros(len(unseen_idx), dtype=bool)
        for b in range(B):
            sc = preds.mean(axis=0).copy() if b == 0 else preds[int(rng.integers(0, self.n_members))].copy()
            sc[used] = -np.inf
            pick = int(np.argmax(sc))
            chosen_local.append(pick)
            used[pick] = True
        return unseen_idx[np.asarray(chosen_local, dtype=np.int64)]


class BoostEnsembleTSBaseline:
    """Bootstrap ensemble of ExtraTrees / randomized trees with Thompson Sampling."""

    def __init__(self, n_members: int = 8) -> None:
        self.n_members = n_members

    def fit_and_select(
        self,
        X_all: np.ndarray,
        Z_all: np.ndarray,
        train_idx: np.ndarray,
        y_train: np.ndarray,
        unseen_idx: np.ndarray,
        batch_size: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        F_all = np.hstack([X_all, Z_all]) if Z_all.shape[1] > 0 else X_all
        X_tr = F_all[train_idx]
        y_std = _standardize_targets(y_train)
        N = len(train_idx)

        preds = np.zeros((self.n_members, len(unseen_idx)), dtype=np.float64)
        for m in range(self.n_members):
            boot = rng.integers(0, N, size=N)
            reg = ExtraTreesRegressor(
                n_estimators=40,
                max_features="sqrt",
                min_samples_leaf=1,
                random_state=int(rng.integers(0, 2**31 - 1)),
                n_jobs=1,
            )
            reg.fit(X_tr[boot], y_std[boot])
            preds[m] = reg.predict(F_all[unseen_idx])

        B = min(batch_size, len(unseen_idx))
        chosen = []
        used = np.zeros(len(unseen_idx), dtype=bool)
        for b in range(B):
            sc = preds.mean(axis=0).copy() if b == 0 else preds[int(rng.integers(0, self.n_members))].copy()
            sc[used] = -np.inf
            pick = int(np.argmax(sc))
            chosen.append(pick)
            used[pick] = True
        return unseen_idx[np.asarray(chosen, dtype=np.int64)]


class AdaLeadBaseline:
    """Faithful discrete-pool AdaLead adaptive evolutionary search (Sinai et al., 2020)."""

    def __init__(self, threshold_kappa: float = 0.05) -> None:
        self.threshold_kappa = threshold_kappa

    def fit_and_select(
        self,
        X_all: np.ndarray,
        aa_idx: np.ndarray,
        train_idx: np.ndarray,
        y_train: np.ndarray,
        unseen_idx: np.ndarray,
        batch_size: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        # Train fast ridge / tree surrogate on observed sequences
        reg = ExtraTreesRegressor(
            n_estimators=60,
            max_features="sqrt",
            random_state=int(rng.integers(0, 2**31 - 1)),
            n_jobs=1,
        )
        reg.fit(X_all[train_idx], _standardize_targets(y_train))

        # Identify high-fitness parents within (1 - kappa) of current max
        y_max = float(np.max(y_train))
        y_min = float(np.min(y_train))
        thresh = y_max - self.threshold_kappa * max(y_max - y_min, 1e-8)
        parent_pos = np.where(y_train >= thresh)[0]
        if len(parent_pos) == 0:
            parent_pos = np.array([int(np.argmax(y_train))])
        parent_pool_idx = train_idx[parent_pos]

        # Restrict candidate neighborhood to unseen variants close in Hamming distance to parents
        parent_aa = aa_idx[parent_pool_idx]  # (P, L)
        unseen_aa = aa_idx[unseen_idx]       # (U, L)
        # Compute min Hamming distance from each unseen variant to any parent
        min_ham = np.full(len(unseen_idx), aa_idx.shape[1], dtype=np.int32)
        for p in range(len(parent_aa)):
            ham = np.sum(unseen_aa != parent_aa[p : p + 1], axis=1)
            min_ham = np.minimum(min_ham, ham)

        # Prefer 1-2 mutation rollout neighborhood; widen if fewer than 4*B candidates
        cand_mask = min_ham <= 1
        if int(np.sum(cand_mask)) < max(4 * batch_size, 32):
            cand_mask = min_ham <= 2
        if int(np.sum(cand_mask)) < max(2 * batch_size, 16):
            # Subsample closest 1024 neighbors
            k_sub = min(1024, len(unseen_idx))
            sub_local = np.argpartition(min_ham, k_sub - 1)[:k_sub]
            cand_pool = unseen_idx[sub_local]
        else:
            cand_pool = unseen_idx[cand_mask]
            if len(cand_pool) > 4096:
                cand_pool = rng.choice(cand_pool, size=4096, replace=False)

        preds = reg.predict(X_all[cand_pool])
        order = np.argsort(-preds)[: min(batch_size, len(cand_pool))]
        return cand_pool[order]
