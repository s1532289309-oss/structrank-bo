"""ESM-2 (650M) sequence evolutionary prior and contextual embedding extractor.

Uses `fair-esm` (`esm2_t33_650M_UR50D`) in bfloat16/float16 on CUDA GPUs to compute:
  1. Exact wild-type masked-marginal evolutionary log-odds `z_esm2` (Meier et al., NeurIPS 2021).
  2. Exact site-mutated contextualized hidden-state delta embeddings `phi_esm2` compressed via
     orthonormal TruncatedSVD for every unique `(position, mutant_aa)` observed in the dataset.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from sklearn.decomposition import TruncatedSVD

from .encodings import AA_TO_IDX, AMINO_ACIDS


class ESM2Extractor:
    """Extracts exact WT masked-marginal log-odds and contextual mutation embeddings via fair-esm."""

    def __init__(
        self,
        model_name: str = "esm2_t33_650M_UR50D",
        device: Optional[str] = None,
        use_amp: bool = True,
    ) -> None:
        import esm

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model_name = model_name

        loader = getattr(esm.pretrained, model_name, None)
        if loader is None:
            raise ValueError(f"Unknown fair-esm model: {model_name}")
        self.model, self.alphabet = loader()
        self.batch_converter = self.alphabet.get_batch_converter()
        self.repr_layer = int(self.model.num_layers)

        if self.device.type == "cuda" and use_amp:
            self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            self.dtype = torch.float32

        self.model = self.model.to(device=self.device, dtype=self.dtype)
        self.model.eval()

        self.mask_idx = int(self.alphabet.mask_idx)
        self.aa_token_ids = [int(self.alphabet.get_idx(aa)) for aa in AMINO_ACIDS]
        self.aa_token_ids_t = torch.tensor(self.aa_token_ids, dtype=torch.long, device=self.device)

    def _tokenize_wt(self, wt_seq: str) -> torch.Tensor:
        _, _, tokens = self.batch_converter([("wt", wt_seq)])
        return tokens[0]  # (L + 2,) with <cls> at 0, aa at 1..L, <eos> at L+1

    @torch.no_grad()
    def extract_for_landscape(
        self,
        wt_seq: str,
        active_positions: np.ndarray,
        aa_idx: np.ndarray,
        is_full_length_dms: bool = False,
        embed_dim: int = 32,
        batch_size: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Extract `(z_esm2, phi_esm2)` for all N variants in a landscape.

        Returns:
            z_esm2: float32 (N,) exact WT masked-marginal log-odds.
            phi_esm2: float32 (N, embed_dim) standardized SVD-compressed contextual embeddings.
        """
        t0 = time.perf_counter()
        L_wt = len(wt_seq)
        pos = np.asarray(active_positions, dtype=np.int64)
        n_var, L_act = aa_idx.shape
        wt_act = np.array([AA_TO_IDX[wt_seq[p]] for p in pos], dtype=np.int64)

        if batch_size is None:
            if L_wt <= 120:
                batch_size = 64
            elif L_wt <= 300:
                batch_size = 32
            elif L_wt <= 600:
                batch_size = 16
            else:
                batch_size = 8

        base_tokens = self._tokenize_wt(wt_seq)

        # 1. Exact WT masked-marginal log-odds table: (L_act, 20)
        mm_table = np.zeros((L_act, 20), dtype=np.float64)
        for start in range(0, L_act, batch_size):
            end = min(start + batch_size, L_act)
            chunk = pos[start:end]
            toks = base_tokens.unsqueeze(0).repeat(len(chunk), 1).to(self.device)
            for bi, p in enumerate(chunk):
                toks[bi, int(p) + 1] = self.mask_idx
            out = self.model(toks, repr_layers=[], return_contacts=False)
            logits = out["logits"].float()  # (B, L+2, V)
            for bi, p in enumerate(chunk):
                lp = torch.log_softmax(logits[bi, int(p) + 1], dim=-1)
                aa_lp = lp[self.aa_token_ids_t].cpu().numpy().astype(np.float64)
                w_idx = wt_act[start + bi]
                mm_table[start + bi] = aa_lp - aa_lp[w_idx]

        z_esm2 = np.zeros(n_var, dtype=np.float64)
        for k in range(L_act):
            z_esm2 += mm_table[k, aa_idx[:, k]]

        # 2. Exact contextual single-mutant representations for all observed (site, aa) pairs
        wt_tok = base_tokens.unsqueeze(0).to(self.device)
        wt_out = self.model(wt_tok, repr_layers=[self.repr_layer], return_contacts=False)
        wt_rep = wt_out["representations"][self.repr_layer][0, 1 : L_wt + 1].float().cpu().numpy()  # (L_wt, D)
        D = wt_rep.shape[1]
        wt_mean = wt_rep.mean(axis=0)  # (D,)

        # Collect unique observed (site_col, aa_i) pairs where aa_i != wt
        unique_pairs: List[Tuple[int, int]] = []
        for k in range(L_act):
            present = np.unique(aa_idx[:, k])
            for a in present:
                if int(a) != int(wt_act[k]):
                    unique_pairs.append((k, int(a)))

        # Store contextual delta vector (D,) for each (k, a): local site delta + global mean delta
        delta_table = np.zeros((L_act, 20, D), dtype=np.float32)
        for start in range(0, len(unique_pairs), batch_size):
            chunk_pairs = unique_pairs[start : start + batch_size]
            toks = base_tokens.unsqueeze(0).repeat(len(chunk_pairs), 1).to(self.device)
            for bi, (k, a) in enumerate(chunk_pairs):
                toks[bi, int(pos[k]) + 1] = self.aa_token_ids[a]
            out = self.model(toks, repr_layers=[self.repr_layer], return_contacts=False)
            reps = out["representations"][self.repr_layer][:, 1 : L_wt + 1].float().cpu().numpy()  # (B, L_wt, D)
            for bi, (k, a) in enumerate(chunk_pairs):
                p = int(pos[k])
                local_d = reps[bi, p] - wt_rep[p]
                global_d = reps[bi].mean(axis=0) - wt_mean
                # Weight local mutated-site shift + global contextual shift
                delta_table[k, a] = (local_d + 4.0 * global_d).astype(np.float32)

        # Compress (L_act, 20, D) -> low-rank projection basis first so memory stays tiny even at N=160k!
        if not is_full_length_dms and L_act <= 6:
            # Per-site SVD preserving site-specific identity (each site gets embed_dim // L_act dims)
            per_site_d = max(4, embed_dim // L_act)
            site_blocks: List[np.ndarray] = []
            for k in range(L_act):
                mat_k = delta_table[k]  # (20, D)
                k_eff = min(per_site_d, 18, D)
                svd = TruncatedSVD(n_components=k_eff, random_state=0)
                proj_k = svd.fit_transform(mat_k).astype(np.float32)  # (20, k_eff)
                site_blocks.append(proj_k[aa_idx[:, k]])  # (N, k_eff)
            phi = np.hstack(site_blocks).astype(np.float32)
        else:
            # Global SVD over all observed single-mutant deltas, then sum across mutated positions
            obs_vecs = np.stack([delta_table[k, a] for (k, a) in unique_pairs], axis=0)
            k_eff = min(embed_dim, obs_vecs.shape[0] - 1, D)
            svd = TruncatedSVD(n_components=k_eff, random_state=0)
            svd.fit(obs_vecs)
            comps = svd.components_.astype(np.float32)  # (k_eff, D)
            # Project lookup table: (L_act, 20, k_eff)
            proj_table = np.einsum("lad,kd->lak", delta_table, comps).astype(np.float32)
            phi = np.zeros((n_var, k_eff), dtype=np.float32)
            for k in range(L_act):
                phi += proj_table[k, aa_idx[:, k]]

        # Standardize embedding matrix cleanly
        phi = (phi - phi.mean(axis=0, keepdims=True)) / (phi.std(axis=0, keepdims=True) + 1e-6)
        elapsed = time.perf_counter() - t0
        print(
            f"    [ESM-2] L_wt={L_wt}, L_act={L_act}, unique_muts={len(unique_pairs)}, "
            f"phi={phi.shape}, done in {elapsed:.1f}s",
            flush=True,
        )
        return z_esm2.astype(np.float32), phi.astype(np.float32)
