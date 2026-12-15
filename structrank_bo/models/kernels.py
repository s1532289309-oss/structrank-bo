"""3D Contact-Graph Modulated Epistatic Kernel + Analytically Marginalized ARD Multi-Prior Kernel.

Decomposes the structured latent fitness covariance as:
    K_total(x, x') = K_prior(x, x') + K_site(x, x') + K_contact(x, x') + K_res(x, x')

where:
  1. K_prior   = sum_m tau_m^2 * z_m(x) * z_m(x') analytically marginalizes the multimodal
                 zero-shot expert weights beta_m ~ N(mu_{0,m}, tau_m^2), propagating modality
                 disagreement into exploration uncertainty and shrinking uninformative experts.
  2. K_site    = sigma_site^2 * (1/L) * sum_p kappa_aa(x_p, x'_p) captures site main effects.
  3. K_contact = sigma_contact^2 * (sum_{p<q} A_pq(sigma_d) kappa_aa(x_p, x'_p) kappa_aa(x_q, x'_q))
                 / (sum_{p<q} A_pq(sigma_d)) concentrates pairwise epistatic capacity along the
                 3D residue C_beta contact graph A_pq(sigma_d) = exp(-D_pq^2 / (2 sigma_d^2)).
  4. K_res     = sigma_res^2 * k_Matern52(phi_mm(x), phi_mm(x'); ell) captures higher-order
                 and non-local multimodal conformational epistasis.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from structrank_bo.data.encodings import GEORGIEV_PSD_SIM


@dataclass
class PoolFeatureBundle:
    """Pre-standardized feature bundle for an entire protein candidate pool."""

    aa_idx: np.ndarray                 # uint8 (N, L_act)
    wt_act_idx: np.ndarray             # uint8 (L_act,) wild-type AA at each active site
    contact_dist: np.ndarray           # float64 (L_act, L_act) 3D C_beta distances in Angstroms
    Z_priors: np.ndarray               # float64 (N, M) standardized zero-shot experts (M >= 0)
    prior_names: List[str]             # Names of the M experts
    phi_blocks: List[np.ndarray]       # List of float32 (N, d_b) embedding blocks (e.g. seq, esm2, mpnn)
    block_names: List[str]             # Names of the embedding blocks

    @property
    def n_pool(self) -> int:
        return int(self.aa_idx.shape[0])

    @property
    def n_sites(self) -> int:
        return int(self.aa_idx.shape[1])

    @property
    def n_priors(self) -> int:
        return int(self.Z_priors.shape[1])

    def slice_indices(self, idx: np.ndarray) -> "PoolFeatureBundle":
        idx = np.asarray(idx, dtype=np.int64)
        return PoolFeatureBundle(
            aa_idx=self.aa_idx[idx],
            wt_act_idx=self.wt_act_idx,
            contact_dist=self.contact_dist,
            Z_priors=self.Z_priors[idx],
            prior_names=list(self.prior_names),
            phi_blocks=[b[idx] for b in self.phi_blocks],
            block_names=list(self.block_names),
        )


def standardize_prior_vector(z: np.ndarray, mode: str = "probit_rank") -> np.ndarray:
    """Transform an arbitrary zero-shot expert score into a canonical prior feature.

    Modes:
      - `probit_rank` (default for StructRank-BO): Monotonic-invariant rank-normal quantile
        z_tilde_m(x) = Phi^{-1}(F_m(z_m(x))) clipped to [-3.5, +3.5]. Strictly invariant to
        any monotone rescaling of expert scores while preserving full Gaussian upper-tail
        resolution for top-0.1% functional hits!
      - `zscore`: Winsorized z-score (used for standard/Tobit linear-mean baselines).
    """
    arr = np.asarray(z, dtype=np.float64)
    if arr.size == 0 or np.std(arr) < 1e-10:
        return np.zeros_like(arr, dtype=np.float64)
    if mode == "probit_rank":
        from scipy.special import ndtri
        from scipy.stats import rankdata

        r = rankdata(arr, method="average")
        u = np.clip((r - 0.5) / float(len(arr)), 2e-4, 1.0 - 2e-4)
        return np.clip(ndtri(u), -3.5, 3.5).astype(np.float64)
    lo, hi = np.percentile(arr, [0.5, 99.5])
    arr = np.clip(arr, lo, hi)
    return (arr - np.mean(arr)) / (np.std(arr) + 1e-8)


def build_feature_bundle(
    landscape,
    prior_keys: Tuple[str, ...] = ("esm2", "mpnn_full", "geo"),
    embedding_keys: Tuple[str, ...] = ("esm2", "mpnn"),
    use_3d_contacts: bool = True,
    prior_mode: str = "probit_rank",
) -> PoolFeatureBundle:
    """Construct a standardized `PoolFeatureBundle` from a loaded `ProteinLandscape`."""
    from structrank_bo.data.encodings import AA_TO_IDX

    aa_idx = landscape.aa_idx.astype(np.uint8)
    pos = np.asarray(landscape.active_positions, dtype=np.int64)
    if landscape.wt_seq and len(landscape.wt_seq) > int(np.max(pos)):
        wt_act = np.array([AA_TO_IDX[landscape.wt_seq[p]] for p in pos], dtype=np.uint8)
    else:
        # Modal residue per column as fallback
        wt_act = np.array([int(np.bincount(aa_idx[:, k]).argmax()) for k in range(aa_idx.shape[1])], dtype=np.uint8)

    if use_3d_contacts and landscape.contact_dist_matrix is not None:
        dist_mat = landscape.contact_dist_matrix.astype(np.float64)
    else:
        # Uniform distance ablation (all pairs equidistant at 8.0 A -> disables 3D contact weighting)
        L = aa_idx.shape[1]
        dist_mat = np.full((L, L), 8.0, dtype=np.float64)
        np.fill_diagonal(dist_mat, 0.0)

    z_cols: List[np.ndarray] = []
    p_names: List[str] = []
    for k in prior_keys:
        if k in landscape.priors:
            z = landscape.priors[k]
            if np.std(z) > 1e-8:
                z_cols.append(standardize_prior_vector(z, mode=prior_mode))
                p_names.append(k)
    if z_cols:
        Z_priors = np.stack(z_cols, axis=1).astype(np.float64)
    else:
        Z_priors = np.zeros((landscape.n_variants, 0), dtype=np.float64)

    X_base, _ = landscape.get_base_features()
    # Normalize base block to unit average squared L2 distance scale
    base_norm = X_base.astype(np.float32)
    base_scale = float(np.sqrt(np.mean(np.sum((base_norm - base_norm.mean(0)) ** 2, axis=1)) + 1e-6))
    phi_blocks: List[np.ndarray] = [base_norm / max(base_scale, 1e-3)]
    b_names: List[str] = ["seq"]

    for ek in embedding_keys:
        if ek in landscape.embeddings:
            emb = landscape.embeddings[ek].astype(np.float32)
            sc = float(np.sqrt(np.mean(np.sum((emb - emb.mean(0)) ** 2, axis=1)) + 1e-6))
            phi_blocks.append(emb / max(sc, 1e-3))
            b_names.append(ek)

    return PoolFeatureBundle(
        aa_idx=aa_idx,
        wt_act_idx=wt_act,
        contact_dist=dist_mat,
        Z_priors=Z_priors,
        prior_names=p_names,
        phi_blocks=phi_blocks,
        block_names=b_names,
    )


class _TrainCache:
    """Precomputed static site-similarity tensors for ultra-fast differentiable training Gram matrix."""

    def __init__(self, tr: PoolFeatureBundle, device: torch.device) -> None:
        self.N = tr.n_pool
        self.L = tr.n_sites
        self.tr = tr

        # Identify sites that actually vary across the training batch (exact reduction for DMS!)
        varies = np.any(tr.aa_idx != tr.aa_idx[0:1, :], axis=0)
        self.var_sites = np.where(varies)[0].astype(np.int64)
        self.const_sites = np.where(~varies)[0].astype(np.int64)
        self.n_var = len(self.var_sites)
        self.n_const = len(self.const_sites)

        # For varying sites, precompute exact identity E_var (L_v, N, N) and Georgiev sim G_var (L_v, N, N)
        if self.n_var > 0:
            aa_v = tr.aa_idx[:, self.var_sites]  # (N, L_v)
            E_v = (aa_v[:, None, :] == aa_v[None, :, :]).transpose(2, 0, 1).astype(np.float64)
            G_v = GEORGIEV_PSD_SIM[aa_v[:, None, :], aa_v[None, :, :]].transpose(2, 0, 1).astype(np.float64)
            self.E_var = torch.tensor(E_v, dtype=torch.float64, device=device)
            self.G_var = torch.tensor(G_v, dtype=torch.float64, device=device)
        else:
            self.E_var = torch.zeros((0, self.N, self.N), dtype=torch.float64, device=device)
            self.G_var = torch.zeros((0, self.N, self.N), dtype=torch.float64, device=device)

        self.D_full = torch.tensor(tr.contact_dist, dtype=torch.float64, device=device)
        self.var_idx_t = torch.tensor(self.var_sites, dtype=torch.long, device=device)
        self.const_idx_t = torch.tensor(self.const_sites, dtype=torch.long, device=device)

        self.Z_tr = torch.tensor(tr.Z_priors, dtype=torch.float64, device=device)
        # Pairwise squared Euclidean distances per embedding block: (N, N)
        self.block_sq_dists: List[torch.Tensor] = []
        for blk in tr.phi_blocks:
            X = torch.tensor(blk, dtype=torch.float64, device=device)
            sq = torch.cdist(X, X, p=2.0).pow(2)
            self.block_sq_dists.append(sq)


class StructContactARDKernel(nn.Module):
    """3D Contact-Graph Modulated Epistatic + ARD Multi-Prior GP Kernel."""

    def __init__(
        self,
        n_priors: int,
        n_blocks: int,
        n_sites: int,
        use_contact_kernel: bool = True,
        use_ard_priors: bool = True,
        learn_edge_multipliers: bool = False,
        prior_mean_init: float = 0.25,
    ) -> None:
        super().__init__()
        self.n_priors = n_priors
        self.n_blocks = n_blocks
        self.n_sites = n_sites
        self.use_contact_kernel = use_contact_kernel and (n_sites >= 2)
        self.use_ard_priors = use_ard_priors and (n_priors > 0)
        self.learn_edge_multipliers = learn_edge_multipliers and self.use_contact_kernel and (n_sites <= 6)

        # 1. Zero-Mode Non-Negative ARD Multi-Prior Parameters:
        # Parameterize mu0_m = a_m^2 in [0, 1.5] and tau_m = b_m^2 in [0, 1.5].
        # Crucial advantage over logit/log-normal: EXACT ZERO (a_m = 0, b_m = 0) is the
        # minimum-penalty mode of the Gaussian hyperprior (no log-barrier at 0!), so
        # anti-correlated or noisy experts (e.g. ESM-2 on T7/avGFP) shrink cleanly to 0.000
        # while strictly preventing collinear sign-flip overfitting at N=8!
        if n_priors > 0:
            a_init = float(np.sqrt(min(0.32 / max(n_priors, 1), 0.28)))
            b_init = float(np.sqrt(0.28 / np.sqrt(max(n_priors, 1))))
            if self.use_ard_priors:
                self.raw_mu0 = nn.Parameter(torch.full((n_priors,), a_init, dtype=torch.float64))
                self.log_tau = nn.Parameter(torch.full((n_priors,), b_init, dtype=torch.float64))
            else:
                self.raw_mu0_shared = nn.Parameter(torch.tensor(a_init, dtype=torch.float64))
                self.log_tau_shared = nn.Parameter(torch.tensor(b_init, dtype=torch.float64))

        # 2. Additive site kernel + Georgiev blending
        self.log_sigma_site = nn.Parameter(torch.tensor(0.0, dtype=torch.float64))
        self.logit_omega = nn.Parameter(torch.tensor(-0.6, dtype=torch.float64))  # ~0.35

        # 3. 3D Contact-Graph pairwise epistatic kernel
        if self.use_contact_kernel:
            self.log_sigma_contact = nn.Parameter(torch.tensor(-0.15, dtype=torch.float64))
            # Soft-bounded interaction scale sigma_d in [3.5, 22.0] A (init ~ 8.5 A)
            self.raw_sigma_d = nn.Parameter(torch.tensor(-0.95, dtype=torch.float64))
            if self.learn_edge_multipliers:
                n_edges = n_sites * (n_sites - 1) // 2
                self.edge_log_mult = nn.Parameter(torch.zeros(n_edges, dtype=torch.float64))

        # 4. Additive Zero-Mode ARD Multimodal Residual Matérn-5/2 Kernels:
        # Base sequence block uses positive log-amplitude; auxiliary PLM/MPNN embedding blocks
        # use zero-mode squared amplitudes sigma_b = c_b^2 so noisy embeddings shrink to EXACT 0
        # without ever diluting exact sequence/contact geometry (strictly nesting Geo+Seq!).
        self.log_sigma_res = nn.Parameter(torch.tensor(-0.2, dtype=torch.float64))
        self.log_block_inv_ell = nn.Parameter(torch.zeros(max(n_blocks, 1), dtype=torch.float64))
        n_aux = max(n_blocks - 1, 0)
        self.aux_block_amp = (
            nn.Parameter(torch.full((n_aux,), 0.35, dtype=torch.float64))
            if n_aux > 0
            else None
        )

    def get_mu0(self) -> Optional[torch.Tensor]:
        if self.n_priors == 0:
            return None
        if self.use_ard_priors:
            return torch.clamp(self.raw_mu0 * self.raw_mu0, max=1.5)
        return torch.clamp(self.raw_mu0_shared * self.raw_mu0_shared, max=1.5).expand(self.n_priors)

    def get_tau(self) -> Optional[torch.Tensor]:
        if self.n_priors == 0:
            return None
        if self.use_ard_priors:
            return torch.clamp(self.log_tau * self.log_tau, max=1.5)
        return torch.clamp(self.log_tau_shared * self.log_tau_shared, max=1.5).expand(self.n_priors)

    @staticmethod
    def _upper_tail_feature_t(Z: torch.Tensor) -> torch.Tensor:
        """Upper-tail softplus feature psi(z) = softplus(z) / 1.5 (zero in lethal tail z << 0)."""
        return F.softplus(Z) / 1.5

    @staticmethod
    def _upper_tail_feature_np(Z: np.ndarray) -> np.ndarray:
        """NumPy exact match to `_upper_tail_feature_t`: log(1 + exp(Z)) / 1.5."""
        return np.logaddexp(0.0, Z) / 1.5

    def get_omega(self) -> torch.Tensor:
        return 0.02 + 0.88 * torch.sigmoid(self.logit_omega)

    def get_sigma_d(self) -> torch.Tensor:
        if not self.use_contact_kernel:
            return torch.tensor(8.0, dtype=torch.float64)
        return 3.5 + 18.5 * torch.sigmoid(self.raw_sigma_d)

    def contact_weight_matrix(self, D_full: torch.Tensor) -> torch.Tensor:
        """Compute symmetric non-negative 3D contact adjacency matrix A (L, L) with zero diagonal."""
        L = D_full.shape[0]
        sigma_d = self.get_sigma_d()
        A = torch.exp(-0.5 * (D_full / sigma_d).pow(2))
        eye = torch.eye(L, dtype=D_full.dtype, device=D_full.device)
        A = A * (1.0 - eye)
        if self.learn_edge_multipliers and L <= 6:
            mult = torch.ones((L, L), dtype=D_full.dtype, device=D_full.device)
            iu, ju = torch.triu_indices(L, L, offset=1, device=D_full.device)
            e_w = torch.exp(torch.clamp(self.edge_log_mult, -1.5, 1.5))
            mult = mult.clone()
            mult[iu, ju] = e_w
            mult[ju, iu] = e_w
            A = A * mult
        return A

    def prior_mean(self, Z: torch.Tensor) -> torch.Tensor:
        if self.n_priors == 0 or Z.shape[1] == 0:
            return torch.zeros(Z.shape[0], dtype=torch.float64, device=Z.device)
        mu0 = self.get_mu0()
        return Z @ mu0

    def hyperprior_log_prob(self) -> torch.Tensor:
        """Gentle log-normal / shrinkage hyperpriors preventing ultra-low-N collapse."""
        lp = torch.tensor(0.0, dtype=torch.float64, device=self.log_sigma_site.device)
        # Keep amplitudes well-scaled on canonical unit probit latent axis
        lp = lp - 0.5 * ((self.log_sigma_site - 0.0) / 1.2).pow(2)
        lp = lp - 0.5 * ((self.log_sigma_res + 0.2) / 1.2).pow(2)
        lp = lp - 0.5 * (self.logit_omega / 2.0).pow(2)
        lp = lp - 0.5 * (self.log_block_inv_ell / 1.2).pow(2).sum()
        if self.aux_block_amp is not None:
            # Zero-mode Gaussian shrinkage on auxiliary PLM/MPNN embedding block amplitudes
            lp = lp - 0.5 * (self.aux_block_amp / 0.45).pow(2).sum()

        if self.use_contact_kernel:
            lp = lp - 0.5 * ((self.log_sigma_contact + 0.15) / 1.2).pow(2)
            lp = lp - 0.5 * ((self.raw_sigma_d + 0.8) / 1.5).pow(2)
            if self.learn_edge_multipliers:
                # Regularize learned edge multipliers tightly around 3D physical contact prior
                lp = lp - 0.5 * (self.edge_log_mult / 0.6).pow(2).sum()

        if self.n_priors > 0:
            # Exact zero-mode Gaussian shrinkage priors on a_m (mu0 = a^2) and b_m (tau = b^2):
            # Minimum penalty is at EXACT ZERO (mu0_m = 0, tau_m = 0) -> automatic anti-negative-transfer!
            if self.use_ard_priors:
                lp = lp - 0.5 * (self.raw_mu0 / 0.65).pow(2).sum()
                lp = lp - 0.5 * (self.log_tau / 0.50).pow(2).sum()
            else:
                lp = lp - 0.5 * (self.raw_mu0_shared / 0.65).pow(2)
                lp = lp - 0.5 * (self.log_tau_shared / 0.50).pow(2)
        return lp

    def gram_train(self, cache: _TrainCache, jitter: float = 1e-5) -> torch.Tensor:
        """Compute exact differentiable (N, N) training Gram matrix K_total."""
        N = cache.N
        L = cache.L
        device = cache.D_full.device

        K = torch.zeros((N, N), dtype=torch.float64, device=device)

        # 1. Analytically marginalized upper-tail ARD Multi-Prior Covariance
        if self.n_priors > 0 and cache.Z_tr.shape[1] > 0:
            tau = self.get_tau()
            Psi_tr = self._upper_tail_feature_t(cache.Z_tr) * tau.unsqueeze(0)
            K = K + Psi_tr @ Psi_tr.T

        # 2. Additive site main-effect kernel + 3D Contact-Graph pairwise epistatic kernel
        omega = self.get_omega()
        sigma_site2 = torch.clamp(torch.exp(2.0 * self.log_sigma_site), min=1e-4, max=25.0)
        if cache.n_var > 0:
            M_var = (1.0 - omega) * cache.E_var + omega * cache.G_var  # (L_v, N, N)
            sum_var = M_var.sum(dim=0)
        else:
            M_var = None
            sum_var = torch.zeros((N, N), dtype=torch.float64, device=device)

        # Constant sites have identical AA across all training samples -> M_p == 1.0 identically
        K_site = sigma_site2 * (sum_var + float(cache.n_const)) / float(max(L, 1))
        K = K + K_site

        if self.use_contact_kernel and L >= 2:
            sigma_con2 = torch.clamp(torch.exp(2.0 * self.log_sigma_contact), min=1e-4, max=25.0)
            A = self.contact_weight_matrix(cache.D_full)  # (L, L), symmetric, diag=0
            A_sum = torch.clamp(A.sum(), min=1e-8)

            # Exact block split into varying sites V and constant sites C (where M_c == 1):
            # sum_{p,q} A_pq M_p M_q = sum_{p,q in V} A_pq M_p M_q
            #                        + 2 * sum_{p in V} (sum_{q in C} A_pq) M_p
            #                        + sum_{p,q in C} A_pq
            acc = torch.zeros((N, N), dtype=torch.float64, device=device)
            if cache.n_var > 0:
                A_vv = A.index_select(0, cache.var_idx_t).index_select(1, cache.var_idx_t)  # (L_v, L_v)
                # (L_v, N*N) -> fast GEMM
                M_flat = M_var.reshape(cache.n_var, N * N)
                AM_flat = A_vv @ M_flat
                acc = acc + (M_flat * AM_flat).sum(dim=0).reshape(N, N)
                if cache.n_const > 0:
                    A_vc = A.index_select(0, cache.var_idx_t).index_select(1, cache.const_idx_t)
                    d_vc = A_vc.sum(dim=1)  # (L_v,)
                    acc = acc + 2.0 * (d_vc[:, None] * M_flat).sum(dim=0).reshape(N, N)
            if cache.n_const > 0:
                A_cc = A.index_select(0, cache.const_idx_t).index_select(1, cache.const_idx_t)
                acc = acc + A_cc.sum()

            K = K + sigma_con2 * (acc / A_sum)

        # 3. Additive Zero-Mode ARD Multimodal Residual Matérn-5/2 Kernels
        if self.n_blocks > 0 and len(cache.block_sq_dists) > 0:
            sigma_res2 = torch.clamp(torch.exp(2.0 * self.log_sigma_res), min=1e-4, max=25.0)
            inv_ell2 = torch.clamp(torch.exp(2.0 * self.log_block_inv_ell), min=1e-3, max=25.0)
            # Base sequence block (always active)
            d2_0 = inv_ell2[0] * cache.block_sq_dists[0]
            d_0 = torch.sqrt(torch.clamp(d2_0, min=0.0) + 1e-12)
            s5_0 = 2.23606797749979 * d_0
            K = K + sigma_res2 * (1.0 + s5_0 + (5.0 / 3.0) * d2_0) * torch.exp(-s5_0)
            # Auxiliary PLM/MPNN embedding blocks with zero-mode squared amplitudes (c_b^2)^2
            if self.aux_block_amp is not None:
                for b_idx in range(1, len(cache.block_sq_dists)):
                    amp_b = torch.clamp(self.aux_block_amp[b_idx - 1].pow(2), max=2.0)
                    d2_b = inv_ell2[b_idx] * cache.block_sq_dists[b_idx]
                    d_b = torch.sqrt(torch.clamp(d2_b, min=0.0) + 1e-12)
                    s5_b = 2.23606797749979 * d_b
                    K = K + (amp_b * amp_b) * (1.0 + s5_b + (5.0 / 3.0) * d2_b) * torch.exp(-s5_b)

        K = 0.5 * (K + K.T) + jitter * torch.eye(N, dtype=torch.float64, device=device)
        return K

    @torch.no_grad()
    def _contact_and_site_cross_np(
        self,
        tr: PoolFeatureBundle,
        te: PoolFeatureBundle,
        omega: float,
        A_np: Optional[np.ndarray],
        chunk_size: int = 2048,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Exact, memory-safe vectorized computation of K_site(tr, te) and K_contact(tr, te).

        Uses the exact WT-relative / training-constant algebraic block decomposition so
        even full-length avGFP (L=233, N_pool=51,714) evaluates in milliseconds on CPU!
        """
        N1, L = tr.aa_idx.shape
        N2 = te.aa_idx.shape[0]
        K_aa = (1.0 - omega) * np.eye(20, dtype=np.float64) + omega * GEORGIEV_PSD_SIM  # (20, 20)

        # Identify sites where training sequences are NOT all equal to a single residue
        ref_aa = tr.aa_idx[0]  # (L,)
        varies = np.any(tr.aa_idx != ref_aa[None, :], axis=0)
        v_sites = np.where(varies)[0]
        c_sites = np.where(~varies)[0]
        L_v = len(v_sites)
        L_c = len(c_sites)

        site_out = np.zeros((N1, N2), dtype=np.float64)
        con_out = np.zeros((N1, N2), dtype=np.float64) if A_np is not None else None
        A_sum = float(np.sum(A_np)) if A_np is not None else 1.0
        A_sum = max(A_sum, 1e-8)

        # Precompute blocks of A for exact decomposition:
        # sum_{p,q} A_pq M_p M_q = M_V^T A_VV M_V + 2 * M_V^T (A_VC m_C) + m_C^T A_CC m_C
        # where for every c in C, M_c(i, j) = K_aa[ref_aa[c], te_aa[j, c]] is INDEPENDENT of i!
        if A_np is not None:
            A_vv = A_np[np.ix_(v_sites, v_sites)] if L_v > 0 else None
            A_vc = A_np[np.ix_(v_sites, c_sites)] if (L_v > 0 and L_c > 0) else None
            A_cc = A_np[np.ix_(c_sites, c_sites)] if L_c > 0 else None

        # Adaptive chunk size so peak RAM stays < 40 MB
        eff_chunk = max(128, min(chunk_size, int(3_000_000 // max(N1 * max(L_v, 1), 1))))

        tr_v = tr.aa_idx[:, v_sites] if L_v > 0 else None  # (N1, L_v)
        ref_c = ref_aa[c_sites] if L_c > 0 else None       # (L_c,)

        for start in range(0, N2, eff_chunk):
            end = min(start + eff_chunk, N2)
            B = end - start

            # Constant-in-train sites contribution: m_C has shape (L_c, B) — independent of i!
            if L_c > 0:
                te_c = te.aa_idx[start:end, c_sites]  # (B, L_c)
                m_C = K_aa[ref_c[None, :], te_c].T    # (L_c, B)
                site_c_vec = np.sum(m_C, axis=0)      # (B,)
                site_out[:, start:end] += site_c_vec[None, :]
            else:
                m_C = None

            # Varying-in-train sites contribution: M_V has shape (L_v, N1, B) — zero Python loop!
            if L_v > 0:
                te_v = te.aa_idx[start:end, v_sites]  # (B, L_v)
                M_V = K_aa[tr_v.T[:, :, None], te_v.T[:, None, :]]  # (L_v, N1, B)
                site_out[:, start:end] += np.sum(M_V, axis=0)

                if con_out is not None:
                    # Term 1: M_V^T A_VV M_V
                    M_flat = M_V.reshape(L_v, N1 * B)
                    acc = np.sum(M_flat * (A_vv @ M_flat), axis=0).reshape(N1, B)
                    # Term 2: 2 * M_V^T (A_VC m_C)
                    if L_c > 0:
                        vc_vec = A_vc @ m_C  # (L_v, B)
                        acc += 2.0 * np.einsum("pnb,pb->nb", M_V, vc_vec)
                    con_out[:, start:end] += acc

            # Term 3: m_C^T A_CC m_C (1D vector over B!)
            if con_out is not None and L_c > 0:
                cc_vec = np.sum(m_C * (A_cc @ m_C), axis=0)  # (B,)
                con_out[:, start:end] += cc_vec[None, :]

        site_out /= float(max(L, 1))
        if con_out is not None:
            con_out /= A_sum
        return site_out, con_out

    @torch.no_grad()
    def gram_cross_np(
        self,
        tr: PoolFeatureBundle,
        te: PoolFeatureBundle,
        chunk_size: int = 2048,
    ) -> np.ndarray:
        """Compute exact cross-covariance matrix K_total(tr, te) of shape (N_tr, N_te) as float64."""
        N1 = tr.n_pool
        N2 = te.n_pool
        K = np.zeros((N1, N2), dtype=np.float64)

        # 1. Upper-tail ARD Multi-Prior Covariance
        if self.n_priors > 0 and tr.Z_priors.shape[1] > 0:
            tau = self.get_tau().detach().cpu().numpy()
            Psi_tr = self._upper_tail_feature_np(tr.Z_priors) * tau[None, :]
            Psi_te = self._upper_tail_feature_np(te.Z_priors) * tau[None, :]
            K += Psi_tr @ Psi_te.T

        # 2. Additive site + 3D Contact-Graph pairwise epistasis
        omega = float(self.get_omega().item())
        sigma_site2 = float(np.clip(np.exp(2.0 * self.log_sigma_site.item()), 1e-4, 25.0))
        A_np = None
        if self.use_contact_kernel and tr.n_sites >= 2:
            D_t = torch.tensor(tr.contact_dist, dtype=torch.float64, device=self.log_sigma_site.device)
            A_np = self.contact_weight_matrix(D_t).detach().cpu().numpy()

        K_site, K_con = self._contact_and_site_cross_np(tr, te, omega, A_np, chunk_size=chunk_size)
        K += sigma_site2 * K_site
        if K_con is not None:
            sigma_con2 = float(np.clip(np.exp(2.0 * self.log_sigma_contact.item()), 1e-4, 25.0))
            K += sigma_con2 * K_con

        # 3. Additive Zero-Mode ARD Multimodal Residual Matérn-5/2 Kernels (chunked)
        if self.n_blocks > 0 and len(tr.phi_blocks) > 0:
            sigma_res2 = float(np.clip(np.exp(2.0 * self.log_sigma_res.item()), 1e-4, 25.0))
            inv_ell2 = np.clip(np.exp(2.0 * self.log_block_inv_ell.detach().cpu().numpy()), 1e-3, 25.0)
            aux_amp2 = (
                np.clip(self.aux_block_amp.detach().cpu().numpy() ** 2, 0.0, 2.0) ** 2
                if self.aux_block_amp is not None
                else np.zeros(0, dtype=np.float64)
            )
            tr_blks = [b.astype(np.float64) for b in tr.phi_blocks]
            tr_sq = [np.sum(b * b, axis=1, keepdims=True) for b in tr_blks]

            for start in range(0, N2, 4096):
                end = min(start + 4096, N2)
                for bi in range(len(tr_blks)):
                    var_b = sigma_res2 if bi == 0 else float(aux_amp2[bi - 1])
                    if var_b < 1e-9:
                        continue
                    te_b = te.phi_blocks[bi][start:end].astype(np.float64)
                    te_sq = np.sum(te_b * te_b, axis=1, keepdims=True).T
                    d2 = inv_ell2[bi] * np.maximum(0.0, tr_sq[bi] + te_sq - 2.0 * (tr_blks[bi] @ te_b.T))
                    d = np.sqrt(d2 + 1e-12)
                    s5 = 2.23606797749979 * d
                    K[:, start:end] += var_b * (1.0 + s5 + (5.0 / 3.0) * d2) * np.exp(-s5)

        return K

    @torch.no_grad()
    def diag_self_np(self, te: PoolFeatureBundle) -> np.ndarray:
        """Compute exact diagonal prior variance diag(K_total(te, te)) of shape (N_te,)."""
        N2 = te.n_pool
        diag = np.zeros(N2, dtype=np.float64)

        if self.n_priors > 0 and te.Z_priors.shape[1] > 0:
            tau = self.get_tau().detach().cpu().numpy()
            Psi_te = self._upper_tail_feature_np(te.Z_priors) * tau[None, :]
            diag += np.sum(Psi_te ** 2, axis=1)

        # Since kappa_aa(a, a) == 1.0 identically for every amino acid a:
        # K_site(x, x) == sigma_site^2 and K_contact(x, x) == sigma_contact^2!
        sigma_site2 = float(np.clip(np.exp(2.0 * self.log_sigma_site.item()), 1e-4, 25.0))
        diag += sigma_site2
        if self.use_contact_kernel and te.n_sites >= 2:
            sigma_con2 = float(np.clip(np.exp(2.0 * self.log_sigma_contact.item()), 1e-4, 25.0))
            diag += sigma_con2
        if self.n_blocks > 0 and len(te.phi_blocks) > 0:
            sigma_res2 = float(np.clip(np.exp(2.0 * self.log_sigma_res.item()), 1e-4, 25.0))
            diag += sigma_res2
            if self.aux_block_amp is not None:
                aux_amp2 = np.clip(self.aux_block_amp.detach().cpu().numpy() ** 2, 0.0, 2.0) ** 2
                diag += float(np.sum(aux_amp2))
        return diag

    @torch.no_grad()
    def get_diagnostics(self, prior_names: List[str], contact_dist: Optional[np.ndarray] = None) -> Dict[str, object]:
        """Extract learned ARD expert scales, 3D contact range, and epistatic edge weights."""
        info: Dict[str, object] = {
            "sigma_site": float(np.exp(self.log_sigma_site.item())),
            "sigma_res": float(np.exp(self.log_sigma_res.item())),
            "omega_georgiev": float(self.get_omega().item()),
            "sigma_contact": float(np.exp(self.log_sigma_contact.item())) if self.use_contact_kernel else 0.0,
            "sigma_d_angstrom": float(self.get_sigma_d().item()) if self.use_contact_kernel else float("nan"),
        }
        if self.n_priors > 0:
            taus = self.get_tau().detach().cpu().numpy()
            mu0s = self.get_mu0().detach().cpu().numpy()
            for name, t, m in zip(prior_names, taus, mu0s):
                info[f"tau_{name}"] = float(t)
                info[f"mu0_{name}"] = float(m)
        if self.use_contact_kernel and contact_dist is not None:
            D_t = torch.tensor(contact_dist, dtype=torch.float64, device=self.log_sigma_site.device)
            A_eff = self.contact_weight_matrix(D_t).detach().cpu().numpy()
            A_norm = A_eff / max(float(np.sum(A_eff)), 1e-8)
            info["contact_weights_norm"] = A_norm
        return info
