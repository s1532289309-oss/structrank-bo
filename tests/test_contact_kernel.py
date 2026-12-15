"""Unit tests verifying 3D Contact-Graph Epistatic Kernel PSD property and exact algebraic equivalence."""

from __future__ import annotations

import numpy as np
import torch

from structrank_bo.data.encodings import GEORGIEV_PSD_SIM
from structrank_bo.models.kernels import PoolFeatureBundle, StructContactARDKernel, _TrainCache


def _brute_force_site_and_contact(
    aa1: np.ndarray,
    aa2: np.ndarray,
    D: np.ndarray,
    omega: float,
    sigma_d: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Reference brute-force O(N1 N2 L^2) implementation of K_site and K_contact."""
    N1, L = aa1.shape
    N2 = aa2.shape[0]
    K_aa = (1.0 - omega) * np.eye(20) + omega * GEORGIEV_PSD_SIM
    A = np.exp(-0.5 * (D / sigma_d) ** 2)
    np.fill_diagonal(A, 0.0)

    M = np.empty((L, N1, N2), dtype=np.float64)
    for p in range(L):
        M[p] = K_aa[aa1[:, p][:, None], aa2[:, p][None, :]]
    K_site = np.mean(M, axis=0)
    K_con = np.zeros((N1, N2), dtype=np.float64)
    for p in range(L):
        for q in range(L):
            if p != q:
                K_con += A[p, q] * M[p] * M[q]
    K_con /= np.sum(A)
    return K_site, K_con


def test_contact_kernel_exact_equivalence_with_constant_sites() -> None:
    """Verify fast block-split training and cross kernels match brute force to <1e-12,
    including when many active sites are constant/all-WT in training (full-length DMS regime!).
    """
    rng = np.random.default_rng(42)
    N_tr, N_te, L = 18, 35, 16

    # Make 10 of 16 sites constant in train (like full-length avGFP/Pab1), but variable in test!
    wt = rng.integers(0, 20, size=(L,), dtype=np.uint8)
    aa_tr = np.broadcast_to(wt[None, :], (N_tr, L)).copy()
    for p in [1, 4, 7, 10, 12, 15]:
        aa_tr[:, p] = rng.integers(0, 20, size=N_tr, dtype=np.uint8)

    aa_te = np.broadcast_to(wt[None, :], (N_te, L)).copy()
    for p in range(L):
        mask = rng.random(N_te) < 0.25
        aa_te[mask, p] = rng.integers(0, 20, size=int(mask.sum()), dtype=np.uint8)

    coords = rng.uniform(0.0, 25.0, size=(L, 3))
    D = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)

    Z_tr = rng.normal(size=(N_tr, 3))
    Z_te = rng.normal(size=(N_te, 3))
    phi_tr = [rng.normal(size=(N_tr, 10)).astype(np.float32)]
    phi_te = [rng.normal(size=(N_te, 10)).astype(np.float32)]

    tr = PoolFeatureBundle(aa_tr, wt, D, Z_tr, ["a", "b", "c"], phi_tr, ["seq"])
    te = PoolFeatureBundle(aa_te, wt, D, Z_te, ["a", "b", "c"], phi_te, ["seq"])

    kern = StructContactARDKernel(n_priors=3, n_blocks=1, n_sites=L, use_contact_kernel=True)
    omega = float(kern.get_omega().item())
    sigma_d = float(kern.get_sigma_d().item())
    A = kern.contact_weight_matrix(torch.tensor(D, dtype=torch.float64)).detach().cpu().numpy()

    # 1. Compare vectorized cross kernel against brute-force reference
    site_fast, con_fast = kern._contact_and_site_cross_np(tr, te, omega, A, chunk_size=11)
    site_ref, con_ref = _brute_force_site_and_contact(aa_tr, aa_te, D, omega, sigma_d)
    assert np.max(np.abs(site_fast - site_ref)) < 1e-12
    assert np.max(np.abs(con_fast - con_ref)) < 1e-12

    # 2. Compare gram_train (PyTorch) against gram_cross_np(tr, tr)
    cache = _TrainCache(tr, torch.device("cpu"))
    K_train_pt = kern.gram_train(cache, jitter=0.0).detach().numpy()
    K_train_np = kern.gram_cross_np(tr, tr, chunk_size=7)
    assert np.max(np.abs(K_train_pt - K_train_np)) < 1e-11

    # 3. Verify strict positive definiteness of K_train and diag_self_np exact match
    eigs = np.linalg.eigvalsh(K_train_pt)
    assert float(eigs.min()) > 0.0
    K_te_te = kern.gram_cross_np(te, te)
    diag_fast = kern.diag_self_np(te)
    assert np.max(np.abs(diag_fast - np.diag(K_te_te))) < 1e-11
