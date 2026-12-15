"""Faithful reference implementation of TobitGE-BO (Yan, 2026) for fair head-to-head benchmarking.

Implements all components of TobitGE-BO under identical paired seeds and ultra-low-N budgets:
  1. Canonical range-normalized shifted Box-Cox-Tanh global-epistasis warping w_tilde(y) in [0, 1]
     with exact analytic change-of-variables Jacobian log w_tilde'(y).
  2. Unified left-/right-censored Tobit GP likelihood with adaptive background noise-floor
     censoring, damped Newton-Raphson MAP, and 1-step implicit Laplace differentiation.
  3. Linear additive + Matérn-5/2 epistatic composite kernel with optional round-level drift
     random intercept and learnable linear prior mean m(x) = beta_0 + beta^T z(x).
  4. Portfolio latent-space `GP-BUCB-PE` batch acquisition via rank-1 Schur downdates.

Supports `Seq`, `ESM-2`, and `Multimodal` (ESM-2 + ProteinMPNN + Geo) feature modes so
TobitGE-BO is evaluated both in its published ESM-2 configuration and with identical
multimodal features as StructRank-BO.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from structrank_bo.acquisition.hidpp import select_bucb_pe_batch
from structrank_bo.models.probit_math import log_phi_mills_hessian

_LOG_2PI = math.log(2.0 * math.pi)


class CanonicalBoxCoxTanhWarping(nn.Module):
    """Canonical range-normalized shifted Box-Cox-Tanh monotonic warping in [0, 1]."""

    def __init__(self, n_tanh: int = 2) -> None:
        super().__init__()
        self.raw_lam = nn.Parameter(torch.tensor(0.3, dtype=torch.float64))     # -> lam in (0.05, 1.5)
        self.raw_delta = nn.Parameter(torch.tensor(-1.8, dtype=torch.float64))  # -> delta in (0.015, 0.5)
        self.n_tanh = n_tanh
        if n_tanh > 0:
            self.raw_c = nn.Parameter(torch.full((n_tanh,), -2.5, dtype=torch.float64))
            self.raw_d = nn.Parameter(torch.full((n_tanh,), 0.0, dtype=torch.float64))
            self.e = nn.Parameter(torch.linspace(-0.8, 0.4, n_tanh, dtype=torch.float64))

    def _raw_w_and_deriv(self, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        lam = 0.05 + 1.45 * torch.sigmoid(self.raw_lam)
        delta = 0.015 + 0.485 * torch.sigmoid(self.raw_delta)
        yd = torch.clamp(y, min=0.0, max=2.0) + delta
        u = (torch.pow(yd, lam) - 1.0) / lam
        du_dy = torch.pow(yd, lam - 1.0)

        w = u
        dw_du = torch.ones_like(u)
        if self.n_tanh > 0:
            c = torch.nn.functional.softplus(self.raw_c) * 0.25
            d = 0.1 + torch.nn.functional.softplus(self.raw_d)
            for k in range(self.n_tanh):
                arg = d[k] * (u - self.e[k])
                th = torch.tanh(arg)
                w = w + c[k] * th
                dw_du = dw_du + c[k] * d[k] * (1.0 - th * th)
        dw_dy = torch.clamp(dw_du * du_dy, min=1e-12)
        return w, dw_dy

    def forward(self, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (w_tilde(y) in [0, 1], log w_tilde'(y))."""
        y0 = torch.tensor(0.0, dtype=torch.float64, device=y.device)
        y1 = torch.tensor(1.0, dtype=torch.float64, device=y.device)
        w0, _ = self._raw_w_and_deriv(y0)
        w1, _ = self._raw_w_and_deriv(y1)
        span = torch.clamp(w1 - w0, min=1e-8)
        w, dw_dy = self._raw_w_and_deriv(y)
        w_tilde = (w - w0) / span
        log_jac = torch.log(dw_dy) - torch.log(span)
        return w_tilde, log_jac


@dataclass
class TobitReferenceConfig:
    beta_ucb: float = 1.5
    n_opt_steps: int = 45
    lr: float = 0.08
    use_round_intercept: bool = True
    n_tanh: int = 2
    adaptive_bg_floor: bool = True
    jitter: float = 1e-5


class TobitGEReferenceSurrogate:
    """Faithful TobitGE-BO surrogate + GP-BUCB-PE batch acquisition."""

    def __init__(self, config: Optional[TobitReferenceConfig] = None) -> None:
        self.cfg = config or TobitReferenceConfig()
        self.device = torch.device("cpu")

    def _build_kernel_params(self, n_priors: int) -> None:
        self.warp = CanonicalBoxCoxTanhWarping(n_tanh=self.cfg.n_tanh).to(self.device)
        self.beta0 = nn.Parameter(torch.tensor(0.2, dtype=torch.float64, device=self.device))
        self.beta_z = (
            nn.Parameter(torch.full((n_priors,), 0.15, dtype=torch.float64, device=self.device))
            if n_priors > 0
            else None
        )
        self.log_sig_add = nn.Parameter(torch.tensor(-0.5, dtype=torch.float64, device=self.device))
        self.log_sig_epi = nn.Parameter(torch.tensor(-0.3, dtype=torch.float64, device=self.device))
        self.log_ell = nn.Parameter(torch.tensor(0.3, dtype=torch.float64, device=self.device))
        self.log_sig_batch = nn.Parameter(torch.tensor(-2.0, dtype=torch.float64, device=self.device))
        self.log_sig_n = nn.Parameter(torch.tensor(-1.8, dtype=torch.float64, device=self.device))

    def _prior_mean(self, Z: torch.Tensor) -> torch.Tensor:
        m = self.beta0.expand(Z.shape[0])
        if self.beta_z is not None and Z.shape[1] > 0:
            m = m + Z @ self.beta_z
        return m

    def _gram_train(
        self,
        X_add: torch.Tensor,
        X_all: torch.Tensor,
        rounds: Optional[torch.Tensor],
    ) -> torch.Tensor:
        N = X_all.shape[0]
        sig_add2 = torch.clamp(torch.exp(2.0 * self.log_sig_add), 1e-4, 16.0)
        sig_epi2 = torch.clamp(torch.exp(2.0 * self.log_sig_epi), 1e-4, 16.0)
        ell = torch.clamp(torch.exp(self.log_ell), 0.15, 25.0)
        c_norm = max(float(X_add.shape[1]) / 20.0, 1.0)

        K = sig_add2 * (X_add @ X_add.T) / c_norm
        d = torch.cdist(X_all, X_all, p=2.0) / ell
        s5 = 2.23606797749979 * d
        K = K + sig_epi2 * (1.0 + s5 + (5.0 / 3.0) * d * d) * torch.exp(-s5)

        if self.cfg.use_round_intercept and rounds is not None:
            sig_b2 = torch.clamp(torch.exp(2.0 * self.log_sig_batch), 1e-6, 4.0)
            same_r = (rounds[:, None] == rounds[None, :]).to(torch.float64)
            K = K + sig_b2 * same_r

        K = 0.5 * (K + K.T) + self.cfg.jitter * torch.eye(N, dtype=torch.float64, device=self.device)
        return K

    def _tobit_lik_terms(
        self,
        f: torch.Tensor,
        y_norm: torch.Tensor,
        is_left: torch.Tensor,
        is_right: torch.Tensor,
        c_L: float,
        c_U: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pointwise Tobit log-likelihood, gradient g (N,), and diagonal negative Hessian W (N,)."""
        sig_n = torch.clamp(torch.exp(self.log_sig_n), min=0.02, max=2.0)
        inv_s = 1.0 / sig_n
        inv_s2 = inv_s * inv_s

        w_y, log_jac = self.warp(y_norm)
        tau_L, _ = self.warp(torch.tensor(c_L, dtype=torch.float64, device=f.device))
        tau_U, _ = self.warp(torch.tensor(c_U, dtype=torch.float64, device=f.device))

        # Uncensored Gaussian term
        resid = w_y - f
        ll_obs = -0.5 * _LOG_2PI - torch.log(sig_n) - 0.5 * (resid * resid) * inv_s2 + log_jac
        g_obs = resid * inv_s2
        w_obs = torch.full_like(f, float(inv_s2.item())) * (sig_n / sig_n)  # keep grad wrt sig_n

        # Left-censored: log Phi((tau_L - f) / sig_n)
        u_L = (tau_L - f) * inv_s
        lp_L, r_L, h_L = log_phi_mills_hessian(u_L)
        g_L = -r_L * inv_s
        w_L = h_L * inv_s2

        # Right-censored: log Phi((f - tau_U) / sig_n)
        u_U = (f - tau_U) * inv_s
        lp_U, r_U, h_U = log_phi_mills_hessian(u_U)
        g_U = r_U * inv_s
        w_U = h_U * inv_s2

        ll = torch.where(is_left, lp_L, torch.where(is_right, lp_U, ll_obs))
        g = torch.where(is_left, g_L, torch.where(is_right, g_U, g_obs))
        W = torch.where(is_left, w_L, torch.where(is_right, w_U, w_obs))
        return torch.sum(ll), g, torch.clamp(W, min=1e-12)

    @torch.no_grad()
    def _solve_newton(
        self,
        m: torch.Tensor,
        L_K: torch.Tensor,
        y_norm: torch.Tensor,
        is_left: torch.Tensor,
        is_right: torch.Tensor,
        c_L: float,
        c_U: float,
        f_init: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        N = m.shape[0]
        eye = torch.eye(N, dtype=torch.float64, device=m.device)
        f = m.clone() if f_init is None else f_init.clone()

        def _eval(fv: torch.Tensor):
            ll, g, W = self._tobit_lik_terms(fv, y_norm, is_left, is_right, c_L, c_U)
            u = torch.linalg.solve_triangular(L_K, (fv - m).unsqueeze(1), upper=False).squeeze(1)
            return float((ll - 0.5 * torch.dot(u, u)).item()), g, W

        psi, g, W = _eval(f)
        for _ in range(20):
            M = eye + L_K.T @ (W[:, None] * L_K)
            M = 0.5 * (M + M.T)
            L_M = torch.linalg.cholesky(M)
            b = W * (f - m) + g
            u_new = torch.cholesky_solve((L_K.T @ b).unsqueeze(1), L_M).squeeze(1)
            f_new = m + L_K @ u_new
            step = f_new - f
            if float(torch.max(torch.abs(step)).item()) < 1e-8:
                f = f_new
                break
            alpha = 1.0
            for _ in range(10):
                fc = f + alpha * step
                psic, gc, Wc = _eval(fc)
                if psic >= psi - 1e-12:
                    f, psi, g, W = fc, psic, gc, Wc
                    break
                alpha *= 0.5
        return f

    def fit_and_select(
        self,
        X_all: np.ndarray,
        n_add_dims: int,
        Z_all: np.ndarray,
        train_idx: np.ndarray,
        y_train: np.ndarray,
        rounds_train: np.ndarray,
        unseen_idx: np.ndarray,
        batch_size: int,
    ) -> np.ndarray:
        """Fit TobitGE-BO on observed data and select next batch via GP-BUCB-PE."""
        y_tr = np.asarray(y_train, dtype=np.float64)
        y_min = float(np.min(y_tr))
        y_max = float(np.max(y_tr))
        span = max(y_max - y_min, 1e-8)
        y_norm_np = np.clip((y_tr - y_min) / span, 0.0, 1.0)

        # Adaptive background floor & right-censoring detection (matching TobitGE-BO)
        c_L = 0.005
        if self.cfg.adaptive_bg_floor and float(np.mean(y_norm_np <= 0.06)) >= 0.45:
            c_L = 0.025
        is_left_np = y_norm_np <= c_L
        top_ties = y_norm_np >= 0.995
        is_right_np = top_ties if int(np.sum(top_ties)) >= 2 else np.zeros_like(is_left_np)
        c_U = 0.995

        n_add = max(1, min(n_add_dims, X_all.shape[1]))
        X_tr_all = torch.tensor(X_all[train_idx], dtype=torch.float64, device=self.device)
        X_tr_add = X_tr_all[:, :n_add]
        Z_tr = torch.tensor(Z_all[train_idx], dtype=torch.float64, device=self.device)
        r_tr = torch.tensor(rounds_train, dtype=torch.long, device=self.device)
        y_t = torch.tensor(y_norm_np, dtype=torch.float64, device=self.device)
        left_t = torch.tensor(is_left_np, dtype=torch.bool, device=self.device)
        right_t = torch.tensor(is_right_np, dtype=torch.bool, device=self.device)

        self._build_kernel_params(Z_tr.shape[1])
        params = list(self.warp.parameters()) + [
            self.beta0, self.log_sig_add, self.log_sig_epi, self.log_ell,
            self.log_sig_batch, self.log_sig_n,
        ]
        if self.beta_z is not None:
            params.append(self.beta_z)

        opt = torch.optim.Adam(params, lr=self.cfg.lr)
        eye = torch.eye(len(train_idx), dtype=torch.float64, device=self.device)
        f_warm = None
        best_val = -float("inf")
        best_params = [p.detach().clone() for p in params]

        for _ in range(self.cfg.n_opt_steps):
            opt.zero_grad()
            try:
                m = self._prior_mean(Z_tr)
                K = self._gram_train(X_tr_add, X_tr_all, r_tr)
                L_K = torch.linalg.cholesky(K)
                f_star = self._solve_newton(m.detach(), L_K.detach(), y_t, left_t, right_t, c_L, c_U, f_init=f_warm)
                f_warm = f_star.detach()

                # 1-step implicit differentiation
                _, g0, W0 = self._tobit_lik_terms(f_warm, y_t, left_t, right_t, c_L, c_U)
                M0 = 0.5 * (eye + L_K.T @ (W0[:, None] * L_K) + (eye + L_K.T @ (W0[:, None] * L_K)).T)
                L_M0 = torch.linalg.cholesky(M0)
                b0 = W0 * (f_warm - m) + g0
                u1 = torch.cholesky_solve((L_K.T @ b0).unsqueeze(1), L_M0).squeeze(1)
                f1 = m + L_K @ u1

                ll1, _, W1 = self._tobit_lik_terms(f1, y_t, left_t, right_t, c_L, c_U)
                M1 = eye + L_K.T @ (W1[:, None] * L_K)
                M1 = 0.5 * (M1 + M1.T)
                L_M1 = torch.linalg.cholesky(M1)
                lml = ll1 - 0.5 * torch.dot(u1, u1) - torch.sum(torch.log(torch.diagonal(L_M1)))

                # Mild regularization matching TobitGE-BO
                reg = (
                    -0.5 * ((self.log_ell - 0.3) / 1.5).pow(2)
                    - 0.5 * ((self.log_sig_n + 1.8) / 1.2).pow(2)
                    - 0.5 * ((self.log_sig_add + 0.5) / 1.5).pow(2)
                    - 0.5 * ((self.log_sig_epi + 0.3) / 1.5).pow(2)
                )
                if self.beta_z is not None:
                    reg = reg - 0.5 * (self.beta_z / 1.0).pow(2).sum()

                obj = lml + reg
                if not torch.isfinite(obj):
                    break
                val = float(obj.item())
                if val > best_val:
                    best_val = val
                    best_params = [p.detach().clone() for p in params]
                (-obj).backward()
                torch.nn.utils.clip_grad_norm_(params, 10.0)
                opt.step()
            except RuntimeError:
                break

        with torch.no_grad():
            for p, bp in zip(params, best_params):
                p.copy_(bp)
            m = self._prior_mean(Z_tr)
            K = self._gram_train(X_tr_add, X_tr_all, r_tr)
            L_K = torch.linalg.cholesky(K)
            f_star = self._solve_newton(m, L_K, y_t, left_t, right_t, c_L, c_U)
            _, g_star, W_star = self._tobit_lik_terms(f_star, y_t, left_t, right_t, c_L, c_U)
            M = eye + L_K.T @ (W_star[:, None] * L_K)
            M = 0.5 * (M + M.T)
            L_M = torch.linalg.cholesky(M)

            L_K_np = L_K.cpu().numpy()
            L_M_np = L_M.cpu().numpy()
            alpha_np = g_star.cpu().numpy()

            sig_add2 = float(np.clip(np.exp(2.0 * self.log_sig_add.item()), 1e-4, 16.0))
            sig_epi2 = float(np.clip(np.exp(2.0 * self.log_sig_epi.item()), 1e-4, 16.0))
            ell = float(np.clip(np.exp(self.log_ell.item()), 0.15, 25.0))
            b0_np = float(self.beta0.item())
            bz_np = self.beta_z.cpu().numpy() if self.beta_z is not None else None
            c_norm = max(float(n_add) / 20.0, 1.0)

        from scipy.linalg import solve_triangular

        X_tr_np = X_all[train_idx].astype(np.float64)
        X_tr_add_np = X_tr_np[:, :n_add]
        tr_sq = np.sum(X_tr_np * X_tr_np, axis=1, keepdims=True)

        def _cross_K(cand_indices: np.ndarray) -> np.ndarray:
            N2 = len(cand_indices)
            out = np.zeros((len(train_idx), N2), dtype=np.float64)
            for s in range(0, N2, 4096):
                e = min(s + 4096, N2)
                Xc = X_all[cand_indices[s:e]].astype(np.float64)
                out[:, s:e] = sig_add2 * (X_tr_add_np @ Xc[:, :n_add].T) / c_norm
                c_sq = np.sum(Xc * Xc, axis=1, keepdims=True).T
                d2 = np.maximum(0.0, tr_sq + c_sq - 2.0 * (X_tr_np @ Xc.T)) / (ell * ell)
                d = np.sqrt(d2 + 1e-12)
                s5 = 2.23606797749979 * d
                out[:, s:e] += sig_epi2 * (1.0 + s5 + (5.0 / 3.0) * d2) * np.exp(-s5)
            return out

        # Predict on unseen candidates
        K_xu = _cross_K(unseen_idx)
        m_u = np.full(len(unseen_idx), b0_np, dtype=np.float64)
        if bz_np is not None and Z_all.shape[1] > 0:
            m_u += Z_all[unseen_idx] @ bz_np
        mean_u = m_u + K_xu.T @ alpha_np

        V_u = solve_triangular(L_K_np, K_xu, lower=True)
        W_u = solve_triangular(L_M_np, V_u, lower=True)
        k_diag_u = sig_add2 * np.sum(X_all[unseen_idx, :n_add].astype(np.float64) ** 2, axis=1) / c_norm + sig_epi2
        var_u = k_diag_u - np.sum(V_u * V_u, axis=0) + np.sum(W_u * W_u, axis=0)
        std_u = np.sqrt(np.maximum(var_u, 1e-10))

        # Place into full-pool arrays for select_bucb_pe_batch
        mean_all = np.full(X_all.shape[0], -1e9, dtype=np.float64)
        std_all = np.zeros(X_all.shape[0], dtype=np.float64)
        mean_all[unseen_idx] = mean_u
        std_all[unseen_idx] = std_u

        def _cov_fn(sub_idx: np.ndarray) -> np.ndarray:
            Xs = X_all[sub_idx].astype(np.float64)
            K_ss = sig_add2 * (Xs[:, :n_add] @ Xs[:, :n_add].T) / c_norm
            s_sq = np.sum(Xs * Xs, axis=1, keepdims=True)
            d2 = np.maximum(0.0, s_sq + s_sq.T - 2.0 * (Xs @ Xs.T)) / (ell * ell)
            d = np.sqrt(d2 + 1e-12)
            s5 = 2.23606797749979 * d
            K_ss += sig_epi2 * (1.0 + s5 + (5.0 / 3.0) * d2) * np.exp(-s5)

            K_xs = _cross_K(sub_idx)
            V_s = solve_triangular(L_K_np, K_xs, lower=True)
            W_s = solve_triangular(L_M_np, V_s, lower=True)
            cov = K_ss - V_s.T @ V_s + W_s.T @ W_s
            cov = 0.5 * (cov + cov.T)
            np.fill_diagonal(cov, np.maximum(np.diag(cov), 1e-10))
            return cov

        return select_bucb_pe_batch(
            mean_all=mean_all,
            std_all=std_all,
            unseen_idx=unseen_idx,
            cov_fn=_cov_fn,
            batch_size=batch_size,
            beta=self.cfg.beta_ucb,
            top_m=800,
            anchor_slot0=True,
        )
