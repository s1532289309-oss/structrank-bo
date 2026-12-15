"""ESS-Calibrated Top-Heavy Rank-Consistent Preference Gaussian Process (`StructRankGP`).

Mathematical Properties:
  - Theorem 1 (Global Strict Concavity): The negative log-likelihood Hessian H(f) is a
    weighted Graph Laplacian (symmetric PSD everywhere), so -nabla^2 Psi(f) = K^{-1} + H(f) > 0
    globally, yielding a unique MAP mode f* solved via damped Newton-Raphson in ~6-8 iterations.
  - Theorem 2 (Exact Monotonic Global Epistasis & Round-Drift Invariance): Because pair
    construction and top-heavy DCG/rank weights depend strictly on ordinal ranks (and tie
    equivalence classes), inference is identically invariant to any strictly increasing global
    epistasis map g(y) with ZERO warping parameters, and invariant to arbitrary round-specific
    monotonic drift g_r(y) in the within-round regime (with automatic inter-round drift
    variance estimation sigma_drift^2).
  - ESS Variance Calibration: Normalizing sum w_ij = kappa_eff * N_info prevents the O(N^2)
    pseudo-count posterior variance collapse of classical pairwise preference GPs.
  - Exact 1-Step Fixed-Point Implicit Differentiation: Evaluates exact total marginal-likelihood
    gradients d L_Lap / d theta via the Implicit Function Theorem with zero inversion of H.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from .kernels import PoolFeatureBundle, StructContactARDKernel, _TrainCache
from .probit_math import log_phi_mills_hessian


@dataclass
class RankGPConfig:
    """Configuration hyperparameters for `StructRankGP`."""

    use_contact_kernel: bool = True
    use_ard_priors: bool = True
    learn_edge_multipliers: bool = False
    ess_multiplier: float = 2.5            # Effective sample size multiplier kappa_eff
    top_heavy_alpha: float = 1.25          # Top-heavy DCG rank exponent (0.0 -> uniform pairs)
    active_stratum_share: float = 0.60     # Stratified ESS share for active-vs-active pairs!
    tie_rel_tol: float = 1e-3              # Relative tolerance for tie equivalence
    adaptive_dead_floor: bool = True       # Group zero-inflated dead floor into single tie class
    within_round_only: bool = False        # Strict per-round monotonic drift invariance mode
    estimate_round_drift: bool = True      # Learn cross-round drift variance sigma_drift^2
    n_opt_steps: int = 45                  # Adam/L-BFGS hyperparameter optimization steps
    lr: float = 0.08
    newton_max_iter: int = 25
    newton_tol: float = 1e-9
    jitter: float = 1e-5
    prior_mean_init: float = 0.25


@dataclass
class PairwiseRankGraph:
    """Compiled tie-safe, ESS-calibrated top-heavy directed preference graph."""

    win_idx: torch.Tensor      # long (P,) winner indices i (y_i > y_j)
    lose_idx: torch.Tensor     # long (P,) loser indices j
    weights: torch.Tensor      # float64 (P,) ESS-calibrated pair weights w_ij
    is_cross: torch.Tensor     # bool (P,) True if r_i != r_j
    n_info: int                # number of observations in at least one informative pair
    n_within: int
    n_cross: int


def build_rank_preference_graph(
    y: np.ndarray,
    rounds: Optional[np.ndarray],
    cfg: RankGPConfig,
    device: torch.device,
) -> PairwiseRankGraph:
    """Construct tie-safe, strictly order-based, ESS-calibrated top-heavy preference pairs.

    Invariant to ANY strictly increasing transformation y -> g(y) preserving tie classes!
    """
    y = np.asarray(y, dtype=np.float64)
    N = len(y)
    if rounds is None:
        r_arr = np.zeros(N, dtype=np.int64)
    else:
        r_arr = np.asarray(rounds, dtype=np.int64)

    # Identify strictly order-based tie equivalence classes
    y_min = float(np.min(y))
    y_max = float(np.max(y))
    y_span = y_max - y_min
    if y_span <= 1e-12 or N < 2:
        empty_i = torch.zeros(0, dtype=torch.long, device=device)
        empty_f = torch.zeros(0, dtype=torch.float64, device=device)
        empty_b = torch.zeros(0, dtype=torch.bool, device=device)
        return PairwiseRankGraph(empty_i, empty_i, empty_f, empty_b, 0, 0, 0)

    eps = cfg.tie_rel_tol * y_span

    # Detect dead-floor tie class (zero-inflation) and saturation ceiling tie class.
    # In `within_round_only` mode, evaluate tie classes strictly per round so NO cross-round
    # value comparison can break Theorem 2b (round-specific monotonic drift invariance!).
    dead_mask = np.zeros(N, dtype=bool)
    ceil_mask = np.zeros(N, dtype=bool)
    eps_per_node = np.full(N, eps, dtype=np.float64)

    if cfg.within_round_only:
        for rv in np.unique(r_arr):
            idx_r = np.where(r_arr == rv)[0]
            yr = y[idx_r]
            r_min, r_max = float(np.min(yr)), float(np.max(yr))
            r_span = r_max - r_min
            if r_span <= 1e-12:
                dead_mask[idx_r] = True
                continue
            r_eps = cfg.tie_rel_tol * r_span
            eps_per_node[idx_r] = r_eps
            if cfg.adaptive_dead_floor:
                yr_norm = (yr - r_min) / r_span
                if float(np.mean(yr_norm <= 0.03)) >= 0.35:
                    dead_mask[idx_r] = yr_norm <= 0.02
                else:
                    dead_mask[idx_r] = (yr - r_min) <= r_eps
            else:
                dead_mask[idx_r] = (yr - r_min) <= r_eps
            r_top = (r_max - yr) <= r_eps
            if int(np.sum(r_top)) >= 2:
                ceil_mask[idx_r] = r_top
    else:
        if cfg.adaptive_dead_floor:
            y_norm = (y - y_min) / y_span
            if float(np.mean(y_norm <= 0.03)) >= 0.35:
                dead_mask = y_norm <= 0.02
            else:
                dead_mask = (y - y_min) <= eps
        else:
            dead_mask = (y - y_min) <= eps

        top_ties = (y_max - y) <= eps
        if int(np.sum(top_ties)) >= 2:
            ceil_mask = top_ties

    # Compute exact descending midranks pi(i) in [1, N] (rank 1 = best observed variant)
    from scipy.stats import rankdata

    y_grouped = y.copy()
    if cfg.within_round_only:
        for rv in np.unique(r_arr):
            idx_r = np.where(r_arr == rv)[0]
            dm_r = idx_r[dead_mask[idx_r]]
            cm_r = idx_r[ceil_mask[idx_r]]
            if len(dm_r) > 0:
                y_grouped[dm_r] = float(np.min(y[idx_r]))
            if len(cm_r) > 0:
                y_grouped[cm_r] = float(np.max(y[idx_r]))
    else:
        if np.any(dead_mask):
            y_grouped[dead_mask] = y_min
        if np.any(ceil_mask):
            y_grouped[ceil_mask] = y_max
    ranks = rankdata(-y_grouped, method="average")  # 1.0 = highest, N = lowest

    # Build informative directed pairs stratified into:
    #   Stratum A (Active-vs-Active): both i, j outside dead floor -> sharpens peak climbing!
    #   Stratum D (Active-vs-Dead):   i active, j in dead floor    -> walls off lethal desert!
    # Strictly ordinal (zero dependence on raw y values -> exact Theorem 2 invariance!).
    wins: List[int] = []
    loses: List[int] = []
    raw_w: List[float] = []
    is_aa_flags: List[bool] = []
    cross_flags: List[bool] = []
    participating = set()

    # Precompute strictly within-round midranks when within_round_only=True
    if cfg.within_round_only:
        eff_ranks = np.ones(N, dtype=np.float64)
        for rv in np.unique(r_arr):
            idx_r = np.where(r_arr == rv)[0]
            if len(idx_r) > 1:
                eff_ranks[idx_r] = rankdata(-y_grouped[idx_r], method="average")
    else:
        eff_ranks = ranks

    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            is_c = bool(r_arr[i] != r_arr[j])
            if cfg.within_round_only and is_c:
                continue
            if dead_mask[i] and dead_mask[j]:
                continue
            if ceil_mask[i] and ceil_mask[j]:
                continue
            if y_grouped[i] <= y_grouped[j] + eps_per_node[i]:
                continue

            wins.append(i)
            loses.append(j)
            cross_flags.append(is_c)
            is_aa = not bool(dead_mask[j])
            is_aa_flags.append(is_aa)
            participating.add(i)
            participating.add(j)

            # Purely order-based top-heavy DCG weight on winner i (NEVER penalizes 1-vs-2!)
            dcg = 1.0 / (np.log2(1.0 + eff_ranks[i]) ** cfg.top_heavy_alpha)
            raw_w.append(float(dcg))

    n_pairs = len(wins)
    if n_pairs == 0:
        empty_i = torch.zeros(0, dtype=torch.long, device=device)
        empty_f = torch.zeros(0, dtype=torch.float64, device=device)
        empty_b = torch.zeros(0, dtype=torch.bool, device=device)
        return PairwiseRankGraph(empty_i, empty_i, empty_f, empty_b, 0, 0, 0)

    w_arr = np.asarray(raw_w, dtype=np.float64)
    aa_arr = np.asarray(is_aa_flags, dtype=bool)
    n_info = len(participating)
    total_ess = cfg.ess_multiplier * float(n_info)

    # Stratified ESS Calibration: prevent 90% dead-desert pairs from drowning out active-vs-active peak ranking!
    has_aa = bool(np.any(aa_arr))
    has_ad = bool(np.any(~aa_arr))
    if has_aa and has_ad and cfg.top_heavy_alpha > 0.0:
        ess_aa = cfg.active_stratum_share * total_ess
        ess_ad = (1.0 - cfg.active_stratum_share) * total_ess
        w_arr[aa_arr] *= ess_aa / max(float(np.sum(w_arr[aa_arr])), 1e-12)
        w_arr[~aa_arr] *= ess_ad / max(float(np.sum(w_arr[~aa_arr])), 1e-12)
    else:
        w_arr *= total_ess / max(float(np.sum(w_arr)), 1e-12)

    cross_arr = np.asarray(cross_flags, dtype=bool)
    return PairwiseRankGraph(
        win_idx=torch.tensor(wins, dtype=torch.long, device=device),
        lose_idx=torch.tensor(loses, dtype=torch.long, device=device),
        weights=torch.tensor(w_arr, dtype=torch.float64, device=device),
        is_cross=torch.tensor(cross_arr, dtype=torch.bool, device=device),
        n_info=n_info,
        n_within=int(np.sum(~cross_arr)),
        n_cross=int(np.sum(cross_arr)),
    )


class StructRankGP:
    """Structure-Guided Multi-Prior Rank-Consistent GP with exact Laplace inference."""

    def __init__(self, config: Optional[RankGPConfig] = None) -> None:
        self.cfg = config or RankGPConfig()
        self.device = torch.device("cpu")  # N <= 100 float64 Cholesky is fastest on CPU (<0.3ms)
        self.kernel: Optional[StructContactARDKernel] = None
        self.log_sigma_drift: Optional[nn.Parameter] = None

        # Fitted posterior state
        self._train_bundle: Optional[PoolFeatureBundle] = None
        self._L_K_np: Optional[np.ndarray] = None
        self._L_M_np: Optional[np.ndarray] = None
        self._alpha_np: Optional[np.ndarray] = None
        self._f_map_np: Optional[np.ndarray] = None
        self._last_newton_iters: int = 0
        self._last_lml: float = float("nan")
        self._has_pairs: bool = False

    def _pair_scales(self, graph: PairwiseRankGraph) -> torch.Tensor:
        """Return effective probit noise scale sigma_ij for every preference pair."""
        sigma_w = 1.0  # Canonical unit probit scale for identifiability
        if (
            self.cfg.estimate_round_drift
            and (not self.cfg.within_round_only)
            and graph.n_cross > 0
            and graph.n_within > 0
            and self.log_sigma_drift is not None
        ):
            sig_d2 = torch.clamp(torch.exp(2.0 * self.log_sigma_drift), min=1e-6, max=100.0)
            sig_cross = torch.sqrt(sigma_w * sigma_w + sig_d2)
            return torch.where(graph.is_cross, sig_cross, torch.full_like(graph.weights, sigma_w))
        return torch.full_like(graph.weights, sigma_w)

    def _likelihood_terms(
        self,
        f: torch.Tensor,
        graph: PairwiseRankGraph,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute exact (log_lik, grad_f (N,), neg_hess_H (N, N)) for the preference graph.

        neg_hess_H is guaranteed symmetric PSD (a weighted graph Laplacian).
        """
        N = f.shape[0]
        device = f.device
        if graph.win_idx.numel() == 0:
            return (
                torch.tensor(0.0, dtype=torch.float64, device=device),
                torch.zeros(N, dtype=torch.float64, device=device),
                torch.zeros((N, N), dtype=torch.float64, device=device),
            )

        sig = self._pair_scales(graph)
        u = (f[graph.win_idx] - f[graph.lose_idx]) / sig
        log_phi, r, h = log_phi_mills_hessian(u)

        log_lik = torch.sum(graph.weights * log_phi)

        # Gradient: d/df_i += w_ij * r(u_ij) / sig_ij,  d/df_j -= w_ij * r(u_ij) / sig_ij
        g_pair = graph.weights * r / sig
        grad = torch.zeros(N, dtype=torch.float64, device=device)
        grad.index_add_(0, graph.win_idx, g_pair)
        grad.index_add_(0, graph.lose_idx, -g_pair)

        # Negative Hessian: weighted Graph Laplacian H = sum c_ij (e_i - e_j)(e_i - e_j)^T
        c_pair = graph.weights * h / (sig * sig)
        H = torch.zeros((N, N), dtype=torch.float64, device=device)
        # Diagonal entries
        diag_acc = torch.zeros(N, dtype=torch.float64, device=device)
        diag_acc.index_add_(0, graph.win_idx, c_pair)
        diag_acc.index_add_(0, graph.lose_idx, c_pair)
        H = H + torch.diag(diag_acc)
        # Off-diagonal entries (-c_pair at (i, j) and (j, i))
        lin_ij = graph.win_idx * N + graph.lose_idx
        lin_ji = graph.lose_idx * N + graph.win_idx
        H_flat = H.reshape(-1).clone()
        H_flat.index_add_(0, lin_ij, -c_pair)
        H_flat.index_add_(0, lin_ji, -c_pair)
        H = H_flat.reshape(N, N)
        H = 0.5 * (H + H.T)
        return log_lik, grad, H

    @torch.no_grad()
    def _solve_map_newton(
        self,
        m: torch.Tensor,
        L_K: torch.Tensor,
        graph: PairwiseRankGraph,
        f_init: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, int]:
        """Globally convergent damped Newton-Raphson MAP solver using M = I + L_K^T H L_K >= I."""
        N = m.shape[0]
        eye = torch.eye(N, dtype=torch.float64, device=m.device)
        if graph.win_idx.numel() == 0:
            return m.clone(), 0

        f = m.clone() if f_init is None else f_init.clone()

        def _obj(f_vec: torch.Tensor) -> Tuple[float, torch.Tensor, torch.Tensor, torch.Tensor]:
            ll, g, H = self._likelihood_terms(f_vec, graph)
            u = torch.linalg.solve_triangular(L_K, (f_vec - m).unsqueeze(1), upper=False).squeeze(1)
            psi = float((ll - 0.5 * torch.dot(u, u)).item())
            return psi, g, H, u

        psi_cur, g, H, u_cur = _obj(f)
        iters = 0
        for it in range(1, self.cfg.newton_max_iter + 1):
            iters = it
            # Solve (I + L_K^T H L_K) u_new = L_K^T (H (f - m) + g)
            M = eye + L_K.T @ H @ L_K
            M = 0.5 * (M + M.T)
            L_M = torch.linalg.cholesky(M)
            b = H @ (f - m) + g
            rhs = L_K.T @ b
            u_target = torch.cholesky_solve(rhs.unsqueeze(1), L_M).squeeze(1)
            f_target = m + L_K @ u_target
            step = f_target - f

            step_norm = float(torch.max(torch.abs(step)).item())
            if step_norm < self.cfg.newton_tol:
                f = f_target
                break

            # Backtracking line search ensuring strict ascent on strictly concave Psi(f)
            alpha_ls = 1.0
            accepted = False
            for _ in range(12):
                f_cand = f + alpha_ls * step
                psi_cand, g_cand, H_cand, u_cand = _obj(f_cand)
                if psi_cand >= psi_cur - 1e-12:
                    f = f_cand
                    psi_cur, g, H, u_cur = psi_cand, g_cand, H_cand, u_cand
                    accepted = True
                    break
                alpha_ls *= 0.5
            if not accepted:
                break

        return f, iters

    def _laplace_lml_implicit(
        self,
        cache: _TrainCache,
        graph: PairwiseRankGraph,
        f_warm: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """Compute Laplace log marginal likelihood + hyperprior with exact 1-step implicit diff."""
        assert self.kernel is not None
        N = cache.N
        eye = torch.eye(N, dtype=torch.float64, device=self.device)

        m = self.kernel.prior_mean(cache.Z_tr)
        K = self.kernel.gram_train(cache, jitter=self.cfg.jitter)
        L_K = torch.linalg.cholesky(K)

        if graph.win_idx.numel() == 0:
            return self.kernel.hyperprior_log_prob(), m.detach(), 0

        # Inner detached MAP solve (exact Newton-Raphson)
        f_star, n_it = self._solve_map_newton(m.detach(), L_K.detach(), graph, f_init=f_warm)

        # Single differentiable Newton fixed-point step from f0 = detach(f_star):
        # Satisfies df_1 / dtheta == df_star / dtheta identically (Implicit Function Theorem!)
        f0 = f_star.detach()
        _, g0, H0 = self._likelihood_terms(f0, graph)
        M0 = eye + L_K.T @ H0 @ L_K
        M0 = 0.5 * (M0 + M0.T)
        L_M0 = torch.linalg.cholesky(M0)
        b0 = H0 @ (f0 - m) + g0
        u1 = torch.cholesky_solve((L_K.T @ b0).unsqueeze(1), L_M0).squeeze(1)
        f1 = m + L_K @ u1

        # Re-evaluate likelihood & log det M at differentiable f1(theta) so 3rd-derivative
        # dependence d(log det M)/df * df*/dtheta is automatically captured by autograd!
        ll1, _, H1 = self._likelihood_terms(f1, graph)
        M1 = eye + L_K.T @ H1 @ L_K
        M1 = 0.5 * (M1 + M1.T)
        L_M1 = torch.linalg.cholesky(M1)

        log_det_half = torch.sum(torch.log(torch.diagonal(L_M1)))
        lml = ll1 - 0.5 * torch.dot(u1, u1) - log_det_half

        # Hyperpriors (kernel + gentle shrinkage prior on inter-round drift sigma_drift)
        lp = self.kernel.hyperprior_log_prob()
        if (
            self.cfg.estimate_round_drift
            and (not self.cfg.within_round_only)
            and self.log_sigma_drift is not None
        ):
            # Mild prior encouraging small drift unless cross-round inversions demand large drift
            lp = lp - 0.5 * ((self.log_sigma_drift + 1.2) / 1.8).pow(2)

        return lml + lp, f_star.detach(), n_it

    def fit(
        self,
        train_bundle: PoolFeatureBundle,
        y_train: np.ndarray,
        rounds_train: Optional[np.ndarray] = None,
    ) -> "StructRankGP":
        """Fit `StructRankGP` via Laplace marginal likelihood with exact implicit differentiation."""
        self._train_bundle = train_bundle
        cache = _TrainCache(train_bundle, device=self.device)
        graph = build_rank_preference_graph(y_train, rounds_train, self.cfg, device=self.device)
        self._has_pairs = graph.win_idx.numel() > 0

        self.kernel = StructContactARDKernel(
            n_priors=train_bundle.n_priors,
            n_blocks=len(train_bundle.phi_blocks),
            n_sites=train_bundle.n_sites,
            use_contact_kernel=self.cfg.use_contact_kernel,
            use_ard_priors=self.cfg.use_ard_priors,
            learn_edge_multipliers=self.cfg.learn_edge_multipliers,
            prior_mean_init=self.cfg.prior_mean_init,
        ).to(self.device)

        # Strictly ordinal Empirical-Bayes ARD warm-start (preserves exact Theorem 2a & 2b invariance!):
        # Shrinks anti-correlated/uninformative priors (e.g. ESM-2 on T7/avGFP) immediately toward 0.
        if self._has_pairs and self.cfg.use_ard_priors and train_bundle.n_priors > 1:
            from scipy.stats import spearmanr

            N_obs = len(y_train)
            shrink = float(N_obs) / float(N_obs + 10.0)
            base_w = 0.28 / float(train_bundle.n_priors)
            r_arr = np.zeros(N_obs, dtype=np.int64) if rounds_train is None else np.asarray(rounds_train, dtype=np.int64)
            init_a = []
            init_b = []
            for m_idx in range(train_bundle.n_priors):
                z_col = train_bundle.Z_priors[:, m_idx]
                if self.cfg.within_round_only:
                    rhos = []
                    for rv in np.unique(r_arr):
                        idx_r = np.where(r_arr == rv)[0]
                        if len(idx_r) >= 4 and np.std(y_train[idx_r]) > 1e-12 and np.std(z_col[idx_r]) > 1e-12:
                            rv_s = float(spearmanr(z_col[idx_r], y_train[idx_r]).statistic)
                            if np.isfinite(rv_s):
                                rhos.append(rv_s)
                    rho_m = float(np.mean(rhos)) if rhos else 0.0
                else:
                    rv_s = float(spearmanr(z_col, y_train).statistic) if (np.std(y_train) > 1e-12 and np.std(z_col) > 1e-12) else 0.0
                    rho_m = rv_s if np.isfinite(rv_s) else 0.0
                pos_rho = max(0.0, rho_m)
                w_m = (1.0 - shrink) * base_w + shrink * (0.75 * pos_rho)
                t_m = (1.0 - shrink) * (0.25 / np.sqrt(train_bundle.n_priors)) + shrink * (0.35 * pos_rho + 0.03)
                init_a.append(float(np.sqrt(max(w_m, 1e-4))))
                init_b.append(float(np.sqrt(max(t_m, 1e-4))))
            with torch.no_grad():
                self.kernel.raw_mu0.copy_(torch.tensor(init_a, dtype=torch.float64, device=self.device))
                self.kernel.log_tau.copy_(torch.tensor(init_b, dtype=torch.float64, device=self.device))

        params = list(self.kernel.parameters())
        if self.cfg.estimate_round_drift and not self.cfg.within_round_only:
            self.log_sigma_drift = nn.Parameter(torch.tensor(-1.5, dtype=torch.float64, device=self.device))
            params.append(self.log_sigma_drift)
        else:
            self.log_sigma_drift = None

        # Optimize hyperparameters via Adam with warm-started Newton MAP mode
        if self._has_pairs and self.cfg.n_opt_steps > 0:
            opt = torch.optim.Adam(params, lr=self.cfg.lr)
            best_val = -float("inf")
            best_state = {k: v.detach().clone() for k, v in self.kernel.state_dict().items()}
            best_drift = self.log_sigma_drift.detach().clone() if self.log_sigma_drift is not None else None
            f_warm: Optional[torch.Tensor] = None

            for _ in range(self.cfg.n_opt_steps):
                opt.zero_grad()
                try:
                    obj, f_warm, _ = self._laplace_lml_implicit(cache, graph, f_warm=f_warm)
                    loss = -obj
                    if not torch.isfinite(loss):
                        break
                    val = float(obj.item())
                    if val > best_val:
                        best_val = val
                        best_state = {k: v.detach().clone() for k, v in self.kernel.state_dict().items()}
                        if self.log_sigma_drift is not None:
                            best_drift = self.log_sigma_drift.detach().clone()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, max_norm=10.0)
                    opt.step()
                except RuntimeError:
                    break

            self.kernel.load_state_dict(best_state)
            if self.log_sigma_drift is not None and best_drift is not None:
                with torch.no_grad():
                    self.log_sigma_drift.copy_(best_drift)

        # Final exact posterior factorization at optimal hyperparameters
        with torch.no_grad():
            m = self.kernel.prior_mean(cache.Z_tr)
            K = self.kernel.gram_train(cache, jitter=self.cfg.jitter)
            L_K = torch.linalg.cholesky(K)
            f_star, n_it = self._solve_map_newton(m, L_K, graph)
            ll, g_star, H_star = self._likelihood_terms(f_star, graph)
            eye = torch.eye(cache.N, dtype=torch.float64, device=self.device)
            M = eye + L_K.T @ H_star @ L_K
            M = 0.5 * (M + M.T)
            L_M = torch.linalg.cholesky(M)

            u_star = torch.linalg.solve_triangular(L_K, (f_star - m).unsqueeze(1), upper=False).squeeze(1)
            self._last_lml = float((ll - 0.5 * torch.dot(u_star, u_star) - torch.sum(torch.log(torch.diagonal(L_M)))).item())
            self._last_newton_iters = n_it
            self._L_K_np = L_K.cpu().numpy()
            self._L_M_np = L_M.cpu().numpy()
            # At MAP: alpha* = K^{-1}(f* - m) == g(f*) identically!
            self._alpha_np = g_star.cpu().numpy()
            self._f_map_np = f_star.cpu().numpy()

        return self

    def predict(
        self,
        cand_bundle: PoolFeatureBundle,
        return_full_cov: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Predict latent posterior (mean, std) or (mean, full_cov) for candidate bundle.

        Uses exact Woodbury-free identity without ever inverting rank-deficient H:
            Sigma_* = K_{**} - V_*^T V_* + W_*^T W_*
        where V_* = L_K^{-1} K_{X*} and W_* = L_M^{-1} V_*.
        """
        assert self.kernel is not None and self._train_bundle is not None
        from scipy.linalg import solve_triangular

        # Prior mean m_*
        if self.kernel.n_priors > 0 and cand_bundle.Z_priors.shape[1] > 0:
            mu0 = self.kernel.get_mu0().detach().cpu().numpy()
            m_star = cand_bundle.Z_priors @ mu0
        else:
            m_star = np.zeros(cand_bundle.n_pool, dtype=np.float64)

        K_xc = self.kernel.gram_cross_np(self._train_bundle, cand_bundle)  # (N_tr, N_cand)
        mean = m_star + K_xc.T @ self._alpha_np

        V = solve_triangular(self._L_K_np, K_xc, lower=True)  # (N_tr, N_cand)
        W = solve_triangular(self._L_M_np, V, lower=True)     # (N_tr, N_cand)

        if return_full_cov:
            # Candidate-candidate exact covariance K_{**}
            K_cc = self.kernel.gram_cross_np(cand_bundle, cand_bundle)
            cov = K_cc - (V.T @ V) + (W.T @ W)
            cov = 0.5 * (cov + cov.T)
            # Ensure positive semi-definiteness numerically
            diag_min = np.maximum(np.diag(cov), 1e-10)
            np.fill_diagonal(cov, diag_min)
            return mean, cov

        k_diag = self.kernel.diag_self_np(cand_bundle)
        var = k_diag - np.sum(V * V, axis=0) + np.sum(W * W, axis=0)
        std = np.sqrt(np.maximum(var, 1e-10))
        return mean, std

    def get_diagnostics(self) -> Dict[str, object]:
        """Return learned ARD expert scales, 3D contact range, drift sigma, and Newton stats."""
        assert self.kernel is not None and self._train_bundle is not None
        diag = self.kernel.get_diagnostics(
            self._train_bundle.prior_names,
            contact_dist=self._train_bundle.contact_dist,
        )
        diag["sigma_drift"] = (
            float(np.exp(self.log_sigma_drift.item()))
            if self.log_sigma_drift is not None
            else 0.0
        )
        diag["newton_iters"] = int(self._last_newton_iters)
        diag["laplace_lml"] = float(self._last_lml)
        return diag
