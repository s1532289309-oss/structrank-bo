"""Horizon-Aware Information-Directed k-DPP Batch Acquisition (`H-IDPP`) and Batch Baselines.

Key Design (`H-IDPP`):
  1. Horizon-Adaptive Quality Score: schedules exploration weight beta_t linearly from
     beta_init (early discovery) to beta_final (late surgical exploitation) over remaining
     ultra-low-N rounds t = 1..T.
  2. Slot-0 Exploitation Anchor: deterministically locks slot 0 to argmax mu(x) so tiny
     B = 8 batches never miss the #1 predicted peak.
  3. Exact Greedy MAP k-DPP Diversity (Chen et al., NeurIPS 2018): constructs an L-ensemble
     kernel L_{ab} = q_a * C^{post}_{ab} * q_b combining standardized quality q_a = exp(eta_t * z_a)
     with the 3D-contact-informed posterior predictive correlation C^{post}_{ab}, and selects
     slots 1..B-1 via O(B^2 M) incremental Cholesky updates maximizing log det L_{S, S}.
"""

from __future__ import annotations

from typing import Callable, Optional, Tuple

import numpy as np


def _prefilter_candidates(
    mean: np.ndarray,
    std: np.ndarray,
    unseen_idx: np.ndarray,
    beta: float,
    top_m: int,
) -> np.ndarray:
    """Select top-M unseen candidate indices, always guaranteeing inclusion of argmax mean."""
    score = mean[unseen_idx] + beta * std[unseen_idx]
    m_eff = min(top_m, len(unseen_idx))
    if m_eff >= len(unseen_idx):
        return unseen_idx.copy()

    # Include top-(m_eff - 1) by acquisition score + top-1 by pure mean (and top-1 by std)
    top_part = np.argpartition(-score, m_eff - 1)[:m_eff]
    cand = set(int(unseen_idx[i]) for i in top_part)
    best_mean_pos = int(unseen_idx[int(np.argmax(mean[unseen_idx]))])
    cand.add(best_mean_pos)
    return np.array(sorted(cand), dtype=np.int64)


def select_hidpp_batch(
    mean_all: np.ndarray,
    std_all: np.ndarray,
    unseen_idx: np.ndarray,
    cov_fn: Callable[[np.ndarray], np.ndarray],
    batch_size: int,
    round_idx: int,
    n_rounds: int,
    beta_init: float = 2.0,
    beta_final: float = 0.45,
    gamma_init: float = 0.22,
    gamma_final: float = 0.0,
    top_m: int = 800,
) -> np.ndarray:
    """Select a batch of `batch_size` unseen indices using Horizon-Aware Information-Directed k-DPP.

    At each batch slot b = 1..B-1 after anchoring slot 0 to argmax mu(x), maintains the exact
    incremental Cholesky conditional determinant ratio:
        d2(i | S) = det(C^{post}_{S U {i}}) / det(C^{post}_S) = sigma^2(i | S) / sigma^2(i)
    and maximizes the scale-consistent Horizon-Aware Information-Directed k-DPP objective:
        S_t(i | S) = mu(i) + beta_t * sigma(i) * sqrt(d2(i | S)) + 0.5 * gamma_t * log(d2(i | S))
    combining conditional uncertainty reduction with early-round log-determinant volume diversity.
    """
    n_unseen = len(unseen_idx)
    B = min(int(batch_size), n_unseen)
    if B <= 0:
        return np.zeros(0, dtype=np.int64)
    if B == 1:
        return np.array([int(unseen_idx[int(np.argmax(mean_all[unseen_idx]))])], dtype=np.int64)

    # Horizon progress rho in [0, 1]
    rho = float(round_idx) / float(max(n_rounds - 1, 1))
    rho = float(np.clip(rho, 0.0, 1.0))
    beta_t = beta_init * (1.0 - rho) + beta_final * rho
    gamma_t = gamma_init * (1.0 - rho) + gamma_final * rho

    sub_idx = _prefilter_candidates(mean_all, std_all, unseen_idx, beta=beta_t, top_m=top_m)
    M = len(sub_idx)
    mu_sub = mean_all[sub_idx]
    sd_sub = std_all[sub_idx]

    # Exact posterior predictive correlation matrix C^{post} on top-M candidates
    cov = cov_fn(sub_idx)
    diag_cov = np.maximum(np.diag(cov), 1e-10)
    sd_exact = np.sqrt(diag_cov)
    inv_sd = 1.0 / sd_exact
    corr = cov * np.outer(inv_sd, inv_sd)
    corr = np.clip(0.5 * (corr + corr.T), -0.9999, 1.0)
    np.fill_diagonal(corr, 1.0)

    selected_local = []
    chosen_mask = np.zeros(M, dtype=bool)

    # Slot 0: pure latent exploitation anchor = argmax mu
    slot0 = int(np.argmax(mu_sub))
    selected_local.append(slot0)
    chosen_mask[slot0] = True

    # Incremental Cholesky factor columns C_chol (B, M) on `corr` (Chen et al., NeurIPS 2018)
    d2 = np.ones(M, dtype=np.float64)
    C_chol = np.zeros((B, M), dtype=np.float64)

    prev = slot0
    for step in range(1, B):
        if step == 1:
            e_vec = corr[prev].copy() / np.sqrt(max(d2[prev], 1e-12))
        else:
            proj = C_chol[: step - 1, prev] @ C_chol[: step - 1, :]
            e_vec = (corr[prev] - proj) / np.sqrt(max(d2[prev], 1e-12))
        C_chol[step - 1] = e_vec
        d2 = np.maximum(d2 - e_vec * e_vec, 1e-12)

        # Conditional std + k-DPP log-det volume diversity term
        cond_sd = sd_exact * np.sqrt(d2)
        scores = mu_sub + beta_t * cond_sd + 0.5 * gamma_t * np.log(d2)
        scores[chosen_mask] = -np.inf
        nxt = int(np.argmax(scores))
        selected_local.append(nxt)
        chosen_mask[nxt] = True
        prev = nxt

    return sub_idx[np.asarray(selected_local, dtype=np.int64)]


def select_bucb_pe_batch(
    mean_all: np.ndarray,
    std_all: np.ndarray,
    unseen_idx: np.ndarray,
    cov_fn: Callable[[np.ndarray], np.ndarray],
    batch_size: int,
    beta: float = 1.5,
    top_m: int = 800,
    anchor_slot0: bool = True,
) -> np.ndarray:
    """Portfolio Latent-Space GP-BUCB-PE batch acquisition via sequential rank-1 Schur downdates."""
    n_unseen = len(unseen_idx)
    B = min(int(batch_size), n_unseen)
    if B <= 0:
        return np.zeros(0, dtype=np.int64)
    if B == 1:
        return np.array([int(unseen_idx[int(np.argmax(mean_all[unseen_idx]))])], dtype=np.int64)

    sub_idx = _prefilter_candidates(mean_all, std_all, unseen_idx, beta=beta, top_m=top_m)
    M = len(sub_idx)
    mu_sub = mean_all[sub_idx]
    cov = cov_fn(sub_idx).copy()
    var = np.maximum(np.diag(cov), 1e-10).copy()

    chosen_mask = np.zeros(M, dtype=bool)
    selected_local = []

    for b in range(B):
        if b == 0 and anchor_slot0:
            scores = mu_sub.copy()
        else:
            scores = mu_sub + beta * np.sqrt(np.maximum(var, 1e-10))
        scores[chosen_mask] = -np.inf
        pick = int(np.argmax(scores))
        selected_local.append(pick)
        chosen_mask[pick] = True

        # Exact rank-1 Schur-complement posterior covariance downdate (assuming tiny obs noise)
        v_pick = float(cov[pick, pick]) + 1e-4
        col = cov[:, pick].copy()
        cov -= np.outer(col, col) / v_pick
        var = np.maximum(np.diag(cov), 1e-10)

    return sub_idx[np.asarray(selected_local, dtype=np.int64)]


def select_joint_ts_batch(
    mean_all: np.ndarray,
    std_all: np.ndarray,
    unseen_idx: np.ndarray,
    cov_fn: Callable[[np.ndarray], np.ndarray],
    batch_size: int,
    rng: np.random.Generator,
    top_m: int = 600,
    anchor_slot0: bool = True,
) -> np.ndarray:
    """Joint multivariate Gaussian Thompson Sampling batch acquisition."""
    n_unseen = len(unseen_idx)
    B = min(int(batch_size), n_unseen)
    if B <= 0:
        return np.zeros(0, dtype=np.int64)

    sub_idx = _prefilter_candidates(mean_all, std_all, unseen_idx, beta=2.0, top_m=top_m)
    M = len(sub_idx)
    mu_sub = mean_all[sub_idx]
    cov = cov_fn(sub_idx).copy()
    cov = 0.5 * (cov + cov.T) + 1e-6 * np.eye(M)
    try:
        L = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.maximum(eigvals, 1e-6)
        L = eigvecs * np.sqrt(eigvals)[None, :]

    chosen_mask = np.zeros(M, dtype=bool)
    selected_local = []
    for b in range(B):
        if b == 0 and anchor_slot0:
            pick = int(np.argmax(mu_sub))
        else:
            sample = mu_sub + L @ rng.standard_normal(M)
            sample[chosen_mask] = -np.inf
            pick = int(np.argmax(sample))
        selected_local.append(pick)
        chosen_mask[pick] = True
    return sub_idx[np.asarray(selected_local, dtype=np.int64)]


def select_topk_batch(
    scores_all: np.ndarray,
    unseen_idx: np.ndarray,
    batch_size: int,
) -> np.ndarray:
    """Marginal top-B selection on unseen candidates."""
    B = min(int(batch_size), len(unseen_idx))
    if B <= 0:
        return np.zeros(0, dtype=np.int64)
    sc = scores_all[unseen_idx]
    order = np.argsort(-sc)[:B]
    return unseen_idx[order]
