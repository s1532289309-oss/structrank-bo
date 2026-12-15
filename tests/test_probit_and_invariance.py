"""Unit tests for extreme-tail probit math, strict concavity, exact monotonic & round-drift
invariance (Theorems 1 & 2), and 1-step implicit Laplace differentiation gradients.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from structrank_bo.models.kernels import PoolFeatureBundle, StructContactARDKernel, _TrainCache
from structrank_bo.models.probit_math import log_phi_mills_hessian
from structrank_bo.models.rank_gp import RankGPConfig, StructRankGP, build_rank_preference_graph


def _make_synthetic_bundle(n: int = 24, L: int = 4, seed: int = 0) -> PoolFeatureBundle:
    rng = np.random.default_rng(seed)
    aa = rng.integers(0, 20, size=(n, L), dtype=np.uint8)
    wt = aa[0].copy()
    coords = rng.uniform(0.0, 15.0, size=(L, 3))
    dist = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    Z = rng.normal(size=(n, 3))
    phi1 = rng.normal(size=(n, 12)).astype(np.float32)
    phi2 = rng.normal(size=(n, 8)).astype(np.float32)
    return PoolFeatureBundle(
        aa_idx=aa,
        wt_act_idx=wt,
        contact_dist=dist,
        Z_priors=Z,
        prior_names=["esm2", "mpnn", "geo"],
        phi_blocks=[phi1, phi2],
        block_names=["seq", "mm"],
    )


def test_probit_extreme_tail_precision_and_derivatives() -> None:
    u = torch.tensor([-500.0, -100.0, -25.0, -8.01, -7.99, -2.0, 0.0, 3.0, 50.0, 500.0], dtype=torch.float64)
    lp, r, h = log_phi_mills_hessian(u)
    assert torch.all(torch.isfinite(lp))
    assert torch.all(torch.isfinite(r))
    assert torch.all(torch.isfinite(h))
    assert torch.all(r >= 0.0)
    assert torch.all((h > 0.0) & (h < 1.0))

    # Continuity across u = -8 splice boundary
    u_left = torch.tensor([-8.0001], dtype=torch.float64)
    u_right = torch.tensor([-7.9999], dtype=torch.float64)
    lp_l, r_l, h_l = log_phi_mills_hessian(u_left)
    lp_r, r_r, h_r = log_phi_mills_hessian(u_right)
    assert abs(float(lp_l - lp_r)) < 2e-3
    assert abs(float(r_l - r_r)) < 2e-3
    assert abs(float(h_l - h_r)) < 1e-3

    # Finite-difference verification of r(u) = d/du log Phi(u) and h(u) = -d/du r(u)
    u_check = torch.tensor([-40.0, -10.0, -3.0, 0.0, 2.5], dtype=torch.float64)
    eps = 1e-5
    lp_p, r_p, _ = log_phi_mills_hessian(u_check + eps)
    lp_m, r_m, _ = log_phi_mills_hessian(u_check - eps)
    _, r_c, h_c = log_phi_mills_hessian(u_check)
    fd_r = (lp_p - lp_m) / (2.0 * eps)
    fd_h = -(r_p - r_m) / (2.0 * eps)
    assert torch.allclose(r_c, fd_r, rtol=1e-5, atol=1e-6)
    assert torch.allclose(h_c, fd_h, rtol=1e-4, atol=1e-6)


def test_theorem1_strict_concavity_and_unique_map() -> None:
    bundle = _make_synthetic_bundle(n=24, L=4, seed=1)
    rng = np.random.default_rng(2)
    y = rng.exponential(scale=0.3, size=24)
    rounds = np.repeat(np.arange(3), 8)

    gp = StructRankGP(RankGPConfig(n_opt_steps=0))
    gp.fit(bundle, y, rounds)
    cache = _TrainCache(bundle, gp.device)
    graph = build_rank_preference_graph(y, rounds, gp.cfg, gp.device)

    with torch.no_grad():
        m = gp.kernel.prior_mean(cache.Z_tr)
        K = gp.kernel.gram_train(cache, jitter=gp.cfg.jitter)
        L_K = torch.linalg.cholesky(K)

        # Solve MAP from two completely different initializations -> must converge to identical unique mode
        f_a, it_a = gp._solve_map_newton(m, L_K, graph, f_init=torch.full_like(m, -5.0))
        f_b, it_b = gp._solve_map_newton(m, L_K, graph, f_init=torch.full_like(m, +5.0))
        assert it_a <= 15 and it_b <= 15
        assert torch.max(torch.abs(f_a - f_b)).item() < 1e-7

        # Verify H(f) is symmetric PSD weighted graph Laplacian (H * 1 == 0, eigmin >= 0)
        _, g_a, H_a = gp._likelihood_terms(f_a, graph)
        assert torch.max(torch.abs(H_a - H_a.T)).item() < 1e-12
        assert torch.max(torch.abs(H_a @ torch.ones_like(f_a))).item() < 1e-11
        eigs = torch.linalg.eigvalsh(H_a)
        assert float(eigs.min().item()) >= -1e-11

        # Verify KKT optimality at MAP: g(f*) == K^{-1}(f* - m)
        alpha_kkt = torch.linalg.solve(K, f_a - m)
        assert torch.max(torch.abs(g_a - alpha_kkt)).item() < 1e-7


def test_theorem2a_exact_global_monotonic_epistasis_invariance() -> None:
    bundle = _make_synthetic_bundle(n=30, L=4, seed=7)
    cand = _make_synthetic_bundle(n=50, L=4, seed=8)
    rng = np.random.default_rng(7)
    y = rng.uniform(0.05, 1.0, size=30)
    rounds = np.repeat(np.arange(3), 10)

    # Strictly increasing strongly nonlinear global-epistasis warps
    warps = [
        y ** 3.0,
        np.exp(4.0 * y) - 1.0,
        np.log1p(100.0 * y) + 10.0,
    ]
    cfg = RankGPConfig(adaptive_dead_floor=False, tie_rel_tol=1e-9, n_opt_steps=20)

    gp_ref = StructRankGP(cfg).fit(bundle, y, rounds)
    mu_ref, sd_ref = gp_ref.predict(cand)

    for y_w in warps:
        gp_w = StructRankGP(cfg).fit(bundle, y_w, rounds)
        mu_w, sd_w = gp_w.predict(cand)
        assert abs(gp_ref._last_lml - gp_w._last_lml) < 1e-9
        assert np.max(np.abs(mu_ref - mu_w)) < 1e-9
        assert np.max(np.abs(sd_ref - sd_w)) < 1e-9


def test_theorem2b_exact_round_specific_nonlinear_drift_invariance() -> None:
    bundle = _make_synthetic_bundle(n=24, L=4, seed=11)
    cand = _make_synthetic_bundle(n=40, L=4, seed=12)
    rng = np.random.default_rng(11)
    y = rng.uniform(0.05, 1.0, size=24)
    rounds = np.repeat(np.arange(3), 8)

    # Completely different strictly increasing nonlinear warps per round!
    y_drifted = y.copy()
    y_drifted[rounds == 0] = np.sqrt(y[rounds == 0]) - 2.0
    y_drifted[rounds == 1] = 50.0 * (y[rounds == 1] ** 3.0) + 100.0
    y_drifted[rounds == 2] = np.exp(5.0 * y[rounds == 2]) - 10.0

    cfg = RankGPConfig(
        within_round_only=True,
        adaptive_dead_floor=False,
        tie_rel_tol=1e-9,
        n_opt_steps=20,
    )
    gp_clean = StructRankGP(cfg).fit(bundle, y, rounds)
    gp_drift = StructRankGP(cfg).fit(bundle, y_drifted, rounds)
    mu_c, sd_c = gp_clean.predict(cand)
    mu_d, sd_d = gp_drift.predict(cand)

    assert abs(gp_clean._last_lml - gp_drift._last_lml) < 1e-9
    assert np.max(np.abs(mu_c - mu_d)) < 1e-9
    assert np.max(np.abs(sd_c - sd_d)) < 1e-9


def test_implicit_laplace_gradient_matches_finite_differences() -> None:
    bundle = _make_synthetic_bundle(n=16, L=4, seed=21)
    rng = np.random.default_rng(21)
    y = rng.uniform(0.0, 1.0, size=16)
    rounds = np.repeat(np.arange(2), 8)

    gp = StructRankGP(RankGPConfig(n_opt_steps=0, estimate_round_drift=True, learn_edge_multipliers=True))
    gp.fit(bundle, y, rounds)
    cache = _TrainCache(bundle, gp.device)
    graph = build_rank_preference_graph(y, rounds, gp.cfg, gp.device)

    params = list(gp.kernel.parameters()) + [gp.log_sigma_drift]
    for p in params:
        if p.grad is not None:
            p.grad.zero_()

    obj, _, _ = gp._laplace_lml_implicit(cache, graph)
    obj.backward()
    analytic_grads = [p.grad.detach().clone().reshape(-1) for p in params]

    eps = 1e-5
    for p, ag in zip(params, analytic_grads):
        flat = p.data.reshape(-1)
        for idx in range(flat.numel()):
            orig = float(flat[idx].item())
            with torch.no_grad():
                flat[idx] = orig + eps
                val_p, _, _ = gp._laplace_lml_implicit(cache, graph)
                flat[idx] = orig - eps
                val_m, _, _ = gp._laplace_lml_implicit(cache, graph)
                flat[idx] = orig
            fd = float((val_p - val_m).item()) / (2.0 * eps)
            an = float(ag[idx].item())
            assert abs(fd - an) < 2e-4 + 1e-3 * abs(fd), f"Grad mismatch: analytic={an}, fd={fd}"
