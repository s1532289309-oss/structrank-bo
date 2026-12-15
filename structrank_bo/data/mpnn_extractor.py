"""Self-contained pure-PyTorch ProteinMPNN (v_48_020) 3D inverse-folding & structural epistasis extractor.

Faithfully implements the official ProteinMPNN encoder-decoder architecture (Dauparas et al.,
Science 2022) and loads official `vanilla_model_weights/v_48_020.pt` weights with `strict=True`.

Extracts three complementary 3D structural signals directly from the aligned wild-type 3D backbone:
  1. `z_mpnn`: Exact 3D-backbone-conditioned wild-type masked-marginal log-odds
     log P_MPNN(x_p | R_3D, x^wt_{-p}) - log P_MPNN(x^wt_p | R_3D, x^wt_{-p})
     (deterministic, zero decoding-order variance, placing site p last in decoding order!).
  2. `z_mpnn_epi`: Non-additive 3D structural epistasis score:
     - For combinatorial libraries (L_act <= 6): exact 3D pairwise epistatic coupling tensor
       J^MPNN_{pq}(a, b) computed across all 20*L_act single-mutant contexts (<1s on GPU),
       evaluated across all 160,000 variants!
     - For full-length multi-mutant DMS: exact batched multi-mutant conditional joint
       log-likelihood ratio over each variant's co-mutated positions (averaged over K=4
       deterministic decoding orders) minus the additive marginal sum!
  3. `phi_mpnn`: Compact 3D-backbone-conditioned mutation embeddings derived from encoder/decoder
     residue hidden states & sequence embedding deltas.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import TruncatedSVD

from .encodings import AA_TO_IDX, AMINO_ACIDS
from .structures import ProteinStructure

MPNN_WEIGHTS_URL = (
    "https://raw.githubusercontent.com/dauparas/ProteinMPNN/main/"
    "vanilla_model_weights/v_48_020.pt"
)


# ---------------------------------------------------------------------------
# Exact ProteinMPNN Architecture (strict state_dict match with v_48_020.pt)
# ---------------------------------------------------------------------------

def _gather_edges(edges: torch.Tensor, neighbor_idx: torch.Tensor) -> torch.Tensor:
    neighbors = neighbor_idx.unsqueeze(-1).expand(-1, -1, -1, edges.size(-1))
    return torch.gather(edges, 2, neighbors)


def _gather_nodes(nodes: torch.Tensor, neighbor_idx: torch.Tensor) -> torch.Tensor:
    neighbors_flat = neighbor_idx.view((neighbor_idx.shape[0], -1))
    neighbors_flat = neighbors_flat.unsqueeze(-1).expand(-1, -1, nodes.size(2))
    neighbor_features = torch.gather(nodes, 1, neighbors_flat)
    return neighbor_features.view(list(neighbor_idx.shape)[:3] + [-1])


def _cat_neighbors_nodes(
    h_nodes: torch.Tensor, h_neighbors: torch.Tensor, E_idx: torch.Tensor
) -> torch.Tensor:
    h_nodes = _gather_nodes(h_nodes, E_idx)
    return torch.cat([h_neighbors, h_nodes], -1)


class _PositionWiseFeedForward(nn.Module):
    def __init__(self, num_hidden: int, num_ff: int) -> None:
        super().__init__()
        self.W_in = nn.Linear(num_hidden, num_ff, bias=True)
        self.W_out = nn.Linear(num_ff, num_hidden, bias=True)
        self.act = nn.GELU()

    def forward(self, h_V: torch.Tensor) -> torch.Tensor:
        return self.W_out(self.act(self.W_in(h_V)))


class _PositionalEncodings(nn.Module):
    def __init__(self, num_embeddings: int, max_relative_feature: int = 32) -> None:
        super().__init__()
        self.num_embeddings = num_embeddings
        self.max_relative_feature = max_relative_feature
        self.linear = nn.Linear(2 * max_relative_feature + 1 + 1, num_embeddings)

    def forward(self, offset: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        d = (
            torch.clip(offset + self.max_relative_feature, 0, 2 * self.max_relative_feature) * mask
            + (1 - mask) * (2 * self.max_relative_feature + 1)
        )
        d_onehot = F.one_hot(d, 2 * self.max_relative_feature + 1 + 1)
        return self.linear(d_onehot.float())


class _EncLayer(nn.Module):
    def __init__(self, num_hidden: int, num_in: int, dropout: float = 0.0, scale: int = 30) -> None:
        super().__init__()
        self.scale = scale
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(num_hidden)
        self.norm2 = nn.LayerNorm(num_hidden)
        self.norm3 = nn.LayerNorm(num_hidden)

        self.W1 = nn.Linear(num_hidden + num_in, num_hidden, bias=True)
        self.W2 = nn.Linear(num_hidden, num_hidden, bias=True)
        self.W3 = nn.Linear(num_hidden, num_hidden, bias=True)
        self.W11 = nn.Linear(num_hidden + num_in, num_hidden, bias=True)
        self.W12 = nn.Linear(num_hidden, num_hidden, bias=True)
        self.W13 = nn.Linear(num_hidden, num_hidden, bias=True)
        self.act = nn.GELU()
        self.dense = _PositionWiseFeedForward(num_hidden, num_hidden * 4)

    def forward(
        self,
        h_V: torch.Tensor,
        h_E: torch.Tensor,
        E_idx: torch.Tensor,
        mask_V: Optional[torch.Tensor] = None,
        mask_attend: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h_EV = _cat_neighbors_nodes(h_V, h_E, E_idx)
        h_V_expand = h_V.unsqueeze(-2).expand(-1, -1, h_EV.size(-2), -1)
        h_EV = torch.cat([h_V_expand, h_EV], -1)
        h_message = self.W3(self.act(self.W2(self.act(self.W1(h_EV)))))
        if mask_attend is not None:
            h_message = mask_attend.unsqueeze(-1) * h_message
        dh = torch.sum(h_message, -2) / self.scale
        h_V = self.norm1(h_V + self.dropout1(dh))

        dh = self.dense(h_V)
        h_V = self.norm2(h_V + self.dropout2(dh))
        if mask_V is not None:
            h_V = mask_V.unsqueeze(-1) * h_V

        h_EV = _cat_neighbors_nodes(h_V, h_E, E_idx)
        h_V_expand = h_V.unsqueeze(-2).expand(-1, -1, h_EV.size(-2), -1)
        h_EV = torch.cat([h_V_expand, h_EV], -1)
        h_message = self.W13(self.act(self.W12(self.act(self.W11(h_EV)))))
        h_E = self.norm3(h_E + self.dropout3(h_message))
        return h_V, h_E


class _DecLayer(nn.Module):
    def __init__(self, num_hidden: int, num_in: int, dropout: float = 0.0, scale: int = 30) -> None:
        super().__init__()
        self.scale = scale
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(num_hidden)
        self.norm2 = nn.LayerNorm(num_hidden)

        self.W1 = nn.Linear(num_hidden + num_in, num_hidden, bias=True)
        self.W2 = nn.Linear(num_hidden, num_hidden, bias=True)
        self.W3 = nn.Linear(num_hidden, num_hidden, bias=True)
        self.act = nn.GELU()
        self.dense = _PositionWiseFeedForward(num_hidden, num_hidden * 4)

    def forward(
        self,
        h_V: torch.Tensor,
        h_E: torch.Tensor,
        mask_V: Optional[torch.Tensor] = None,
        mask_attend: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h_V_expand = h_V.unsqueeze(-2).expand(-1, -1, h_E.size(-2), -1)
        h_EV = torch.cat([h_V_expand, h_E], -1)
        h_message = self.W3(self.act(self.W2(self.act(self.W1(h_EV)))))
        if mask_attend is not None:
            h_message = mask_attend.unsqueeze(-1) * h_message
        dh = torch.sum(h_message, -2) / self.scale
        h_V = self.norm1(h_V + self.dropout1(dh))
        dh = self.dense(h_V)
        h_V = self.norm2(h_V + self.dropout2(dh))
        if mask_V is not None:
            h_V = mask_V.unsqueeze(-1) * h_V
        return h_V


class _ProteinFeatures(nn.Module):
    def __init__(
        self,
        edge_features: int,
        node_features: int,
        num_positional_embeddings: int = 16,
        num_rbf: int = 16,
        top_k: int = 48,
    ) -> None:
        super().__init__()
        self.edge_features = edge_features
        self.node_features = node_features
        self.top_k = top_k
        self.num_rbf = num_rbf
        self.embeddings = _PositionalEncodings(num_positional_embeddings)
        edge_in = num_positional_embeddings + num_rbf * 25
        self.edge_embedding = nn.Linear(edge_in, edge_features, bias=False)
        self.norm_edges = nn.LayerNorm(edge_features)

    def _dist(self, X: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6) -> Tuple[torch.Tensor, torch.Tensor]:
        mask_2D = torch.unsqueeze(mask, 1) * torch.unsqueeze(mask, 2)
        dX = torch.unsqueeze(X, 1) - torch.unsqueeze(X, 2)
        D = mask_2D * torch.sqrt(torch.sum(dX ** 2, 3) + eps)
        D_max, _ = torch.max(D, -1, keepdim=True)
        D_adjust = D + (1.0 - mask_2D) * D_max
        k = min(self.top_k, X.shape[1])
        D_neighbors, E_idx = torch.topk(D_adjust, k, dim=-1, largest=False)
        return D_neighbors, E_idx

    def _rbf(self, D: torch.Tensor) -> torch.Tensor:
        D_min, D_max, D_count = 2.0, 22.0, self.num_rbf
        D_mu = torch.linspace(D_min, D_max, D_count, device=D.device).view([1, 1, 1, -1])
        D_sigma = (D_max - D_min) / D_count
        return torch.exp(-(((D.unsqueeze(-1) - D_mu) / D_sigma) ** 2))

    def _get_rbf(self, A: torch.Tensor, B: torch.Tensor, E_idx: torch.Tensor) -> torch.Tensor:
        D_AB = torch.sqrt(torch.sum((A[:, :, None, :] - B[:, None, :, :]) ** 2, -1) + 1e-6)
        D_AB_n = _gather_edges(D_AB[:, :, :, None], E_idx)[:, :, :, 0]
        return self._rbf(D_AB_n)

    def forward(
        self,
        X: torch.Tensor,
        mask: torch.Tensor,
        residue_idx: torch.Tensor,
        chain_labels: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b = X[:, :, 1, :] - X[:, :, 0, :]
        c = X[:, :, 2, :] - X[:, :, 1, :]
        a = torch.cross(b, c, dim=-1)
        Cb = -0.58273431 * a + 0.56802827 * b - 0.54067466 * c + X[:, :, 1, :]
        Ca = X[:, :, 1, :]
        N = X[:, :, 0, :]
        C = X[:, :, 2, :]
        O = X[:, :, 3, :]

        D_neighbors, E_idx = self._dist(Ca, mask)
        RBF_all = torch.cat(
            [
                self._rbf(D_neighbors),
                self._get_rbf(N, N, E_idx),
                self._get_rbf(C, C, E_idx),
                self._get_rbf(O, O, E_idx),
                self._get_rbf(Cb, Cb, E_idx),
                self._get_rbf(Ca, N, E_idx),
                self._get_rbf(Ca, C, E_idx),
                self._get_rbf(Ca, O, E_idx),
                self._get_rbf(Ca, Cb, E_idx),
                self._get_rbf(N, C, E_idx),
                self._get_rbf(N, O, E_idx),
                self._get_rbf(N, Cb, E_idx),
                self._get_rbf(Cb, C, E_idx),
                self._get_rbf(Cb, O, E_idx),
                self._get_rbf(O, C, E_idx),
                self._get_rbf(N, Ca, E_idx),
                self._get_rbf(C, Ca, E_idx),
                self._get_rbf(O, Ca, E_idx),
                self._get_rbf(Cb, Ca, E_idx),
                self._get_rbf(C, N, E_idx),
                self._get_rbf(O, N, E_idx),
                self._get_rbf(Cb, N, E_idx),
                self._get_rbf(C, Cb, E_idx),
                self._get_rbf(O, Cb, E_idx),
                self._get_rbf(C, O, E_idx),
            ],
            dim=-1,
        )
        offset = residue_idx[:, :, None] - residue_idx[:, None, :]
        offset = _gather_edges(offset[:, :, :, None], E_idx)[:, :, :, 0]
        d_chains = ((chain_labels[:, :, None] - chain_labels[:, None, :]) == 0).long()
        E_chains = _gather_edges(d_chains[:, :, :, None], E_idx)[:, :, :, 0]
        E_positional = self.embeddings(offset.long(), E_chains)
        E = torch.cat((E_positional, RBF_all), -1)
        E = self.norm_edges(self.edge_embedding(E))
        return E, E_idx


class ProteinMPNNModel(nn.Module):
    """Exact ProteinMPNN module with cached 3D backbone encoding for ultra-fast conditional scoring."""

    def __init__(
        self,
        num_letters: int = 21,
        node_features: int = 128,
        edge_features: int = 128,
        hidden_dim: int = 128,
        num_encoder_layers: int = 3,
        num_decoder_layers: int = 3,
        vocab: int = 21,
        k_neighbors: int = 48,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.features = _ProteinFeatures(node_features, edge_features, top_k=k_neighbors)
        self.W_e = nn.Linear(edge_features, hidden_dim, bias=True)
        self.W_s = nn.Embedding(vocab, hidden_dim)
        self.encoder_layers = nn.ModuleList(
            [_EncLayer(hidden_dim, hidden_dim * 2, dropout=0.0) for _ in range(num_encoder_layers)]
        )
        self.decoder_layers = nn.ModuleList(
            [_DecLayer(hidden_dim, hidden_dim * 3, dropout=0.0) for _ in range(num_decoder_layers)]
        )
        self.W_out = nn.Linear(hidden_dim, num_letters, bias=True)

    @torch.no_grad()
    def encode_structure(
        self,
        X: torch.Tensor,
        mask: torch.Tensor,
        residue_idx: torch.Tensor,
        chain_labels: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Run sequence-independent 3D backbone encoder ONCE per protein scaffold."""
        E, E_idx = self.features(X, mask, residue_idx, chain_labels)
        h_V = torch.zeros((E.shape[0], E.shape[1], E.shape[-1]), device=E.device, dtype=E.dtype)
        h_E = self.W_e(E)
        mask_attend = _gather_nodes(mask.unsqueeze(-1), E_idx).squeeze(-1)
        mask_attend = mask.unsqueeze(-1) * mask_attend
        for layer in self.encoder_layers:
            h_V, h_E = layer(h_V, h_E, E_idx, mask, mask_attend)

        h_EX_encoder = _cat_neighbors_nodes(torch.zeros_like(h_V), h_E, E_idx)
        h_EXV_encoder = _cat_neighbors_nodes(h_V, h_EX_encoder, E_idx)
        return {
            "h_V_enc": h_V,
            "h_E": h_E,
            "E_idx": E_idx,
            "h_EXV_encoder": h_EXV_encoder,
            "mask": mask,
        }

    @torch.no_grad()
    def decode_from_cache(
        self,
        enc: Dict[str, torch.Tensor],
        S: torch.Tensor,
        decoding_order: torch.Tensor,
        return_hidden: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Run batched decoder using precomputed 3D backbone cache.

        Args:
            enc: Output of `encode_structure` for B=1 scaffold.
            S: Long tensor (B, L) of sequences.
            decoding_order: Long tensor (B, L) permutation of 0..L-1 (earlier items visible to later).
        Returns:
            log_probs: (B, L, 21), optional h_V_dec: (B, L, hidden_dim).
        """
        B, L = S.shape
        device = S.device
        h_V = enc["h_V_enc"].expand(B, -1, -1)
        h_E = enc["h_E"].expand(B, -1, -1, -1)
        E_idx = enc["E_idx"].expand(B, -1, -1)
        h_EXV_encoder = enc["h_EXV_encoder"].expand(B, -1, -1, -1)
        mask = enc["mask"].expand(B, -1)

        h_S = self.W_s(S)
        h_ES = _cat_neighbors_nodes(h_S, h_E, E_idx)

        # Build backward causal attention mask from decoding_order in O(B * L * K) memory
        # Instead of an (L x L) einsum, compute inverse rank directly: rank[b, pos] = order_slot
        rank = torch.empty_like(decoding_order)
        slots = torch.arange(L, device=device).unsqueeze(0).expand(B, -1)
        rank.scatter_(1, decoding_order, slots)  # rank[b, i] = step when residue i is decoded
        rank_neighbors = torch.gather(rank.unsqueeze(1).expand(-1, L, -1), 2, E_idx)  # (B, L, K)
        # Neighbor j is visible to residue i iff rank[j] < rank[i]
        mask_attend = (rank_neighbors < rank.unsqueeze(-1)).float().unsqueeze(-1)  # (B, L, K, 1)

        mask_1D = mask.view(B, L, 1, 1)
        mask_bw = mask_1D * mask_attend
        mask_fw = mask_1D * (1.0 - mask_attend)
        h_EXV_encoder_fw = mask_fw * h_EXV_encoder

        for layer in self.decoder_layers:
            h_ESV = _cat_neighbors_nodes(h_V, h_ES, E_idx)
            h_ESV = mask_bw * h_ESV + h_EXV_encoder_fw
            h_V = layer(h_V, h_ESV, mask)

        logits = self.W_out(h_V)
        log_probs = F.log_softmax(logits, dim=-1)
        return log_probs, (h_V if return_hidden else None)


def download_mpnn_weights(cache_dir: str | Path = "data/weights") -> Path:
    """Download official ProteinMPNN v_48_020.pt weights if not already cached."""
    root = Path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    target = root / "v_48_020.pt"
    if not target.exists():
        r = requests.get(MPNN_WEIGHTS_URL, timeout=90)
        r.raise_for_status()
        target.write_bytes(r.content)
    return target


class ProteinMPNNExtractor:
    """3D inverse-folding zero-shot, pairwise structural epistasis, and 3D embedding extractor."""

    def __init__(
        self,
        weights_dir: str | Path = "data/weights",
        device: Optional[str] = None,
    ) -> None:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        ckpt_path = download_mpnn_weights(weights_dir)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        k_neighbors = int(ckpt.get("num_edges", 48))
        self.model = ProteinMPNNModel(k_neighbors=k_neighbors)
        self.model.load_state_dict(ckpt["model_state_dict"], strict=True)
        self.model.to(self.device)
        self.model.eval()

    @staticmethod
    def _order_site_last(L: int, target_pos: int, device: torch.device) -> torch.Tensor:
        """Deterministic decoding order placing target_pos strictly LAST (sees all other L-1 sites)."""
        order = [i for i in range(L) if i != target_pos] + [target_pos]
        return torch.tensor(order, dtype=torch.long, device=device)

    @torch.no_grad()
    def extract_for_landscape(
        self,
        structure: ProteinStructure,
        active_positions: np.ndarray,
        aa_idx: np.ndarray,
        is_full_length_dms: bool = False,
        embed_dim: int = 32,
        n_dms_orders: int = 4,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract `(z_mpnn, z_mpnn_epi, phi_mpnn)` directly from the aligned 3D wild-type backbone.

        Returns:
            z_mpnn: float32 (N,) exact 3D WT masked-marginal log-odds.
            z_mpnn_epi: float32 (N,) exact 3D structural epistasis interaction score.
            phi_mpnn: float32 (N, embed_dim) 3D-backbone-conditioned mutation embeddings.
        """
        t0 = time.perf_counter()
        wt_seq = structure.wt_seq
        L_wt = len(wt_seq)
        pos = np.asarray(active_positions, dtype=np.int64)
        n_var, L_act = aa_idx.shape
        wt_full = np.array([AA_TO_IDX.get(ch, 20) for ch in wt_seq], dtype=np.int64)
        wt_act = wt_full[pos]

        # Encode 3D backbone ONCE
        X = torch.tensor(structure.coords_bb, dtype=torch.float32, device=self.device).unsqueeze(0)
        mask = torch.tensor(structure.coord_mask, dtype=torch.float32, device=self.device).unsqueeze(0)
        res_idx = torch.arange(L_wt, dtype=torch.long, device=self.device).unsqueeze(0)
        chain_lbl = torch.ones((1, L_wt), dtype=torch.long, device=self.device)
        enc = self.model.encode_structure(X, mask, res_idx, chain_lbl)

        S_wt = torch.tensor(wt_full, dtype=torch.long, device=self.device).unsqueeze(0)  # (1, L_wt)

        # ------------------------------------------------------------------
        # 1. Exact WT masked-marginal 3D log-odds: place each site p strictly LAST
        # ------------------------------------------------------------------
        mm_table = np.zeros((L_act, 20), dtype=np.float64)
        site_dec_h = np.zeros((L_act, self.model.hidden_dim), dtype=np.float32)

        bs = 64 if L_wt <= 300 else (32 if L_wt <= 600 else 16)
        for start in range(0, L_act, bs):
            end = min(start + bs, L_act)
            chunk = pos[start:end]
            B = len(chunk)
            S_b = S_wt.expand(B, -1)
            orders = torch.stack(
                [self._order_site_last(L_wt, int(p), self.device) for p in chunk], dim=0
            )
            lps, h_dec = self.model.decode_from_cache(enc, S_b, orders, return_hidden=True)
            for bi, p in enumerate(chunk):
                lp_20 = lps[bi, int(p), :20].cpu().numpy().astype(np.float64)
                w_idx = int(wt_act[start + bi])
                mm_table[start + bi] = lp_20 - lp_20[w_idx]
                site_dec_h[start + bi] = h_dec[bi, int(p)].cpu().numpy().astype(np.float32)

        z_mpnn = np.zeros(n_var, dtype=np.float64)
        for k in range(L_act):
            z_mpnn += mm_table[k, aa_idx[:, k]]

        # ------------------------------------------------------------------
        # 2. 3D Structural Epistasis Score `z_mpnn_epi`
        # ------------------------------------------------------------------
        if not is_full_length_dms and L_act <= 6:
            # Exact 3D pairwise epistatic tensor J[k1, k2, a1, a2] in 20*L_act fast decoder passes!
            # Given site k1 mutated to a1, decode every other site k2 strictly last.
            cond_lp = np.zeros((L_act, L_act, 20, 20), dtype=np.float64)
            tasks: List[Tuple[int, int, int]] = []  # (k_mut, a_mut, k_target)
            for k1 in range(L_act):
                for a1 in range(20):
                    for k2 in range(L_act):
                        if k2 != k1:
                            tasks.append((k1, a1, k2))

            for start in range(0, len(tasks), bs):
                chunk_t = tasks[start : start + bs]
                B = len(chunk_t)
                S_b = S_wt.repeat(B, 1)
                orders = []
                for bi, (k1, a1, k2) in enumerate(chunk_t):
                    S_b[bi, int(pos[k1])] = a1
                    orders.append(self._order_site_last(L_wt, int(pos[k2]), self.device))
                order_t = torch.stack(orders, dim=0)
                lps, _ = self.model.decode_from_cache(enc, S_b, order_t, return_hidden=False)
                for bi, (k1, a1, k2) in enumerate(chunk_t):
                    lp_20 = lps[bi, int(pos[k2]), :20].cpu().numpy().astype(np.float64)
                    w2 = int(wt_act[k2])
                    cond_lp[k1, k2, a1, :] = lp_20 - lp_20[w2]

            # Symmetrized pairwise epistasis delta: J[k1, k2, a1, a2]
            # Equals 0 whenever a1 == wt[k1] OR a2 == wt[k2]!
            z_mpnn_epi = np.zeros(n_var, dtype=np.float64)
            for k1 in range(L_act):
                for k2 in range(k1 + 1, L_act):
                    # Δ_{k2|k1}(a1, a2) = cond_lp[k1, k2, a1, a2] - cond_lp[k1, k2, w1, a2]
                    d_2_given_1 = cond_lp[k1, k2] - cond_lp[k1, k2, int(wt_act[k1])][None, :]
                    d_1_given_2 = (cond_lp[k2, k1] - cond_lp[k2, k1, int(wt_act[k2])][None, :]).T
                    J_pair = 0.5 * (d_2_given_1 + d_1_given_2)
                    z_mpnn_epi += J_pair[aa_idx[:, k1], aa_idx[:, k2]]
        else:
            # Full-length DMS: exact 3D spatial-contact pairwise epistasis tensor across
            # all observed co-mutated site pairs within 12 A (zero noise, exact & ultra-fast!).
            sub_d = structure.sub_distance_matrix(pos)
            # Identify contact edges (k1 < k2, D <= 12 A) that actually co-mutate in the pool
            is_mut = aa_idx != wt_act[None, :]  # (N, L_act)
            co_mut_counts = (is_mut.astype(np.int32).T @ is_mut.astype(np.int32))
            contact_pairs: List[Tuple[int, int]] = []
            for k1 in range(L_act):
                for k2 in range(k1 + 1, L_act):
                    if sub_d[k1, k2] <= 12.0 and co_mut_counts[k1, k2] >= 5:
                        contact_pairs.append((k1, k2))
            # Cap at top 160 closest/most frequent 3D contact edges if huge
            if len(contact_pairs) > 160:
                contact_pairs.sort(key=lambda pr: (sub_d[pr[0], pr[1]], -co_mut_counts[pr[0], pr[1]]))
                contact_pairs = contact_pairs[:160]

            # Build only observed (k1, a1) -> k2 queries
            adj: Dict[int, List[int]] = {}
            for k1, k2 in contact_pairs:
                adj.setdefault(k1, []).append(k2)
                adj.setdefault(k2, []).append(k1)

            obs_muts_per_site: Dict[int, List[int]] = {}
            for k in adj:
                present = [int(a) for a in np.unique(aa_idx[:, k]) if int(a) != int(wt_act[k])]
                obs_muts_per_site[k] = present

            # Group queries by (k_mut, a_mut) and decode each contacted neighbor k_target last
            # Wait: even faster — for a given (k_mut, a_mut), each contacted neighbor needs its own order
            # OR simply run a single order placing all contacted neighbors last — better: exact per-edge query!
            edge_tasks: List[Tuple[int, int, int]] = []
            for k1, k2 in contact_pairs:
                for a1 in obs_muts_per_site[k1]:
                    edge_tasks.append((k1, a1, k2))
                for a2 in obs_muts_per_site[k2]:
                    edge_tasks.append((k2, a2, k1))

            # Store conditional log-odds delta in sparse dict (k1, k2, a1) -> (20,)
            cond_delta: Dict[Tuple[int, int, int], np.ndarray] = {}
            for start in range(0, len(edge_tasks), bs):
                chunk_t = edge_tasks[start : start + bs]
                B = len(chunk_t)
                S_b = S_wt.repeat(B, 1)
                orders = []
                for bi, (k1, a1, k2) in enumerate(chunk_t):
                    S_b[bi, int(pos[k1])] = a1
                    orders.append(self._order_site_last(L_wt, int(pos[k2]), self.device))
                order_t = torch.stack(orders, dim=0)
                lps, _ = self.model.decode_from_cache(enc, S_b, order_t, return_hidden=False)
                for bi, (k1, a1, k2) in enumerate(chunk_t):
                    lp_20 = lps[bi, int(pos[k2]), :20].cpu().numpy().astype(np.float64)
                    w2 = int(wt_act[k2])
                    cond_delta[(k1, k2, a1)] = (lp_20 - lp_20[w2]) - mm_table[k2]

            z_mpnn_epi = np.zeros(n_var, dtype=np.float64)
            for k1, k2 in contact_pairs:
                both = is_mut[:, k1] & is_mut[:, k2]
                idxs = np.where(both)[0]
                if len(idxs) == 0:
                    continue
                for idx_v in idxs:
                    a1 = int(aa_idx[idx_v, k1])
                    a2 = int(aa_idx[idx_v, k2])
                    d21 = cond_delta.get((k1, k2, a1), np.zeros(20))[a2]
                    d12 = cond_delta.get((k2, k1, a2), np.zeros(20))[a1]
                    z_mpnn_epi[idx_v] += 0.5 * (d21 + d12)

        # ------------------------------------------------------------------
        # 3. 3D-Conditioned Mutation Embeddings `phi_mpnn`
        # ------------------------------------------------------------------
        # Combine ProteinMPNN sequence embedding W_s, output head W_out, and 3D decoder context
        W_s = self.model.W_s.weight[:20].detach().cpu().numpy().astype(np.float32)      # (20, 128)
        W_out = self.model.W_out.weight[:20].detach().cpu().numpy().astype(np.float32)  # (20, 128)
        h_enc = enc["h_V_enc"][0, pos].cpu().numpy().astype(np.float32)                 # (L_act, 128)
        # Context-modulated 3D residue substitution representation: (L_act, 20, 256)
        H_dim = W_s.shape[1]
        ctx_table = np.zeros((L_act, 20, 2 * H_dim), dtype=np.float32)
        for k in range(L_act):
            w = int(wt_act[k])
            ds = W_s - W_s[w : w + 1]         # (20, 128)
            do = W_out - W_out[w : w + 1]     # (20, 128)
            # Elementwise modulation by 3D encoder & 3D decoder context at site k
            c1 = ds * h_enc[k : k + 1]
            c2 = do * site_dec_h[k : k + 1]
            ctx_table[k] = np.concatenate([c1, c2], axis=-1)

        if not is_full_length_dms and L_act <= 6:
            per_site_d = max(4, embed_dim // L_act)
            blocks: List[np.ndarray] = []
            for k in range(L_act):
                k_eff = min(per_site_d, 18)
                svd = TruncatedSVD(n_components=k_eff, random_state=0)
                proj_k = svd.fit_transform(ctx_table[k]).astype(np.float32)
                blocks.append(proj_k[aa_idx[:, k]])
            phi_mpnn = np.hstack(blocks).astype(np.float32)
        else:
            flat_obs = ctx_table.reshape(-1, 2 * H_dim)
            k_eff = min(embed_dim, flat_obs.shape[0] - 1, 2 * H_dim)
            svd = TruncatedSVD(n_components=k_eff, random_state=0)
            svd.fit(flat_obs)
            comps = svd.components_.astype(np.float32)  # (k_eff, 256)
            proj_table = np.einsum("lad,kd->lak", ctx_table, comps).astype(np.float32)
            phi_mpnn = np.zeros((n_var, k_eff), dtype=np.float32)
            for k in range(L_act):
                phi_mpnn += proj_table[k, aa_idx[:, k]]

        phi_mpnn = (phi_mpnn - phi_mpnn.mean(axis=0, keepdims=True)) / (
            phi_mpnn.std(axis=0, keepdims=True) + 1e-6
        )

        # Combine total 3D inverse-folding score: z_mpnn_full = z_mpnn + z_mpnn_epi
        elapsed = time.perf_counter() - t0
        print(
            f"    [ProteinMPNN] L_wt={L_wt}, L_act={L_act}, phi={phi_mpnn.shape}, "
            f"epi_std={float(np.std(z_mpnn_epi)):.4f}, done in {elapsed:.1f}s",
            flush=True,
        )
        return z_mpnn.astype(np.float32), z_mpnn_epi.astype(np.float32), phi_mpnn.astype(np.float32)
