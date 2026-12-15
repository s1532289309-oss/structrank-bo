"""Wild-type 3D protein structure retrieval, exact sequence alignment, and geometric descriptors.

Supports both RCSB PDB experimental crystal structures and AlphaFold Protein Structure DB
models with strict residue-by-residue alignment verification against benchmark WT FASTA
sequences. Zero external bioinformatics binary dependencies required.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import requests

from .encodings import (
    AA_TO_IDX,
    AA_VOLUME_NORM,
    BLOSUM62,
    KYTE_DOOLITTLE_NORM,
    THREE_TO_ONE,
)

# Verified wild-type structure specifications for all 7 benchmark protein scaffolds.
# Each entry lists ordered candidate sources: ('pdb', pdb_id, preferred_chain) or ('afdb', uniprot_id).
SCAFFOLD_STRUCTURE_SPECS: Dict[str, List[Tuple[str, str, Optional[str]]]] = {
    "GB1": [
        ("pdb", "2GI9", "A"),
        ("pdb", "1PGA", "A"),
    ],
    "TrpB": [
        ("pdb", "8VHH", "A"),      # Exact Tm9D8* (Thermotoga maritima TrpB) crystal structure
        ("pdb", "8EGY", "A"),
    ],
    "TEV": [
        ("pdb", "1LVB", "A"),
        ("pdb", "1LVM", "A"),
    ],
    "T7": [
        ("pdb", "1MSW", "D"),
        ("pdb", "1CEZ", "A"),
        ("afdb", "P00573", None),
    ],
    "avGFP": [
        ("afdb", "P42212", None),  # Full 238 aa continuous backbone including S65-Y66-G67
        ("pdb", "2WUR", "A"),
    ],
    "AAV2": [
        ("pdb", "1LP3", "A"),      # High-res VP3 capsid covering all 28 mutated sites (561-588)
        ("afdb", "P03135", None),  # Full-length 735 aa VP1 fallback
    ],
    "Pab1": [
        ("pdb", "1CVJ", "A"),      # Crystal structure of yeast Pab1 RRM1-RRM2
        ("afdb", "P04147", None),  # Full-length 577 aa fallback
    ],
}


@dataclass
class ProteinStructure:
    """Aligned wild-type 3D backbone & side-chain geometric representation."""

    scaffold_name: str
    source_id: str                 # e.g. 'PDB:2GI9:A' or 'AFDB:P42212'
    wt_seq: str
    coords_bb: np.ndarray          # float32 (L_wt, 4, 3) -> [N, CA, C, O]
    coords_cb: np.ndarray          # float32 (L_wt, 3) -> real or virtual C_beta
    coord_mask: np.ndarray         # float32 (L_wt,) -> 1.0 if valid backbone atoms else 0.0
    cb_dist_matrix: np.ndarray     # float64 (L_wt, L_wt) -> pairwise C_beta distances (Angstrom)
    burial: np.ndarray             # float64 (L_wt,) -> normalized coordination burial in [0, 1]
    hse_up: np.ndarray             # float64 (L_wt,) -> normalized upper half-sphere exposure
    hse_down: np.ndarray           # float64 (L_wt,) -> normalized lower half-sphere exposure
    contact_order: np.ndarray      # float64 (L_wt,) -> normalized local contact order
    identity_fraction: float       # sequence identity over aligned residues

    def site_geo_matrix(self, positions: np.ndarray) -> np.ndarray:
        """Return (L_act, 4) per-site 3D geometric features [burial, hse_up, hse_down, co]."""
        p = np.asarray(positions, dtype=np.int64)
        return np.stack(
            [self.burial[p], self.hse_up[p], self.hse_down[p], self.contact_order[p]],
            axis=-1,
        ).astype(np.float32)

    def sub_distance_matrix(self, positions: np.ndarray) -> np.ndarray:
        """Return (L_act, L_act) C_beta distance submatrix for active mutated positions."""
        p = np.asarray(positions, dtype=np.int64)
        return self.cb_dist_matrix[np.ix_(p, p)].copy()


def _virtual_cb(n: np.ndarray, ca: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Compute exact virtual tetrahedral C_beta position from N, CA, C coordinates."""
    b = ca - n
    c_vec = c - ca
    a = np.cross(b, c_vec)
    return (-0.58273431 * a + 0.56802827 * b - 0.54067466 * c_vec + ca).astype(np.float32)


def parse_pdb_chains(pdb_path: str | Path) -> Dict[str, Tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    """Parse all polymer protein chains from a PDB file.

    Returns dict: chain_id -> (seq_str, coords_bb (L,4,3), coords_cb (L,3), valid_mask (L,)).
    """
    chains_res: Dict[str, Dict[Tuple[int, str], Dict[str, object]]] = {}
    chains_order: Dict[str, List[Tuple[int, str]]] = {}

    with open(pdb_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            rec = line[:6].strip()
            if rec == "ENDMDL":
                break
            if rec not in ("ATOM", "HETATM"):
                continue
            atom_name = line[12:16].strip()
            if atom_name not in ("N", "CA", "C", "O", "CB"):
                continue
            altloc = line[16].strip()
            if altloc not in ("", "A", "1"):
                continue
            resname = line[17:20].strip().upper()
            if resname not in THREE_TO_ONE:
                continue
            if rec == "HETATM" and resname not in ("MSE", "SEC", "SEP", "TPO", "PTR", "CSO", "CRO"):
                continue
            chain_id = line[21].strip() or "A"
            try:
                resseq = int(line[22:26].strip())
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
            except ValueError:
                continue
            icode = line[26].strip()
            key = (resseq, icode)

            if chain_id not in chains_res:
                chains_res[chain_id] = {}
                chains_order[chain_id] = []
            if key not in chains_res[chain_id]:
                chains_res[chain_id][key] = {"aa": THREE_TO_ONE[resname], "atoms": {}}
                chains_order[chain_id].append(key)
            atoms = chains_res[chain_id][key]["atoms"]
            if atom_name not in atoms:
                atoms[atom_name] = np.array([x, y, z], dtype=np.float32)

    out: Dict[str, Tuple[str, np.ndarray, np.ndarray, np.ndarray]] = {}
    for ch, keys in chains_order.items():
        seq_chars: List[str] = []
        bb_list: List[np.ndarray] = []
        cb_list: List[np.ndarray] = []
        mask_list: List[float] = []
        for key in keys:
            entry = chains_res[ch][key]
            atoms = entry["atoms"]
            if not all(k in atoms for k in ("N", "CA", "C", "O")):
                continue
            seq_chars.append(str(entry["aa"]))
            n, ca, c, o = atoms["N"], atoms["CA"], atoms["C"], atoms["O"]
            bb_list.append(np.stack([n, ca, c, o], axis=0))
            cb = atoms["CB"] if "CB" in atoms else _virtual_cb(n, ca, c)
            cb_list.append(cb)
            mask_list.append(1.0)
        if len(seq_chars) >= 20:
            out[ch] = (
                "".join(seq_chars),
                np.stack(bb_list, axis=0),
                np.stack(cb_list, axis=0),
                np.asarray(mask_list, dtype=np.float32),
            )
    return out


def align_sequence_to_chain(wt_seq: str, pdb_seq: str) -> Tuple[Dict[int, int], float]:
    """Global-to-local Needleman-Wunsch alignment mapping wt_idx -> pdb_idx.

    Uses free end gaps on the WT sequence (semi-global) so partial crystal domains
    (e.g., AAV2 VP3 or Pab1 RRM1-RRM2) align cleanly to the full-length WT sequence.
    """
    n = len(wt_seq)
    m = len(pdb_seq)
    # Fast exact substring check first
    pos = wt_seq.find(pdb_seq)
    if pos >= 0:
        return {pos + j: j for j in range(m)}, 1.0
    pos2 = pdb_seq.find(wt_seq)
    if pos2 >= 0:
        return {i: pos2 + i for i in range(n)}, 1.0

    # Vectorized banded/standard DP with free end gaps on both ends
    match_sc = 3
    mismatch_sc = -2
    gap_sc = -4

    dp = np.zeros((n + 1, m + 1), dtype=np.int32)
    tb = np.zeros((n + 1, m + 1), dtype=np.uint8)  # 1=diag, 2=up (gap in pdb), 3=left (gap in wt)

    wt_arr = np.frombuffer(wt_seq.encode("ascii"), dtype=np.uint8)
    pdb_arr = np.frombuffer(pdb_seq.encode("ascii"), dtype=np.uint8)

    # Free leading gaps on WT (col 0 = 0) and small penalty on PDB leading gaps
    for j in range(1, m + 1):
        dp[0, j] = 0
        tb[0, j] = 3
    for i in range(1, n + 1):
        dp[i, 0] = 0
        tb[i, 0] = 2

    for i in range(1, n + 1):
        sc_row = np.where(pdb_arr == wt_arr[i - 1], match_sc, mismatch_sc)
        diag = dp[i - 1, :-1] + sc_row
        up = dp[i - 1, 1:] + gap_sc
        best_du = np.maximum(diag, up)
        tb_du = np.where(diag >= up, 1, 2).astype(np.uint8)
        row = dp[i]
        tb_row = tb[i]
        # Sequential left-gap pass along row
        for j in range(1, m + 1):
            left = row[j - 1] + gap_sc
            du = best_du[j - 1]
            if du >= left:
                row[j] = du
                tb_row[j] = tb_du[j - 1]
            else:
                row[j] = left
                tb_row[j] = 3

    # Free trailing gaps: start traceback from max over last row or last column
    best_last_row_j = int(np.argmax(dp[n, :]))
    best_last_col_i = int(np.argmax(dp[:, m]))
    if dp[n, best_last_row_j] >= dp[best_last_col_i, m]:
        i, j = n, best_last_row_j
    else:
        i, j = best_last_col_i, m

    mapping: Dict[int, int] = {}
    n_match = 0
    while i > 0 and j > 0:
        move = tb[i, j]
        if move == 1:
            mapping[i - 1] = j - 1
            if wt_seq[i - 1] == pdb_seq[j - 1]:
                n_match += 1
            i -= 1
            j -= 1
        elif move == 2:
            i -= 1
        else:
            j -= 1

    ident = n_match / max(len(mapping), 1)
    return mapping, float(ident)


def download_pdb_source(
    source_kind: str,
    source_id: str,
    out_dir: Path,
) -> Path:
    """Download a PDB file from RCSB PDB or AlphaFold Protein Structure DB."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if source_kind == "pdb":
        target = out_dir / f"{source_id.upper()}.pdb"
        if not target.exists():
            url = f"https://files.rcsb.org/download/{source_id.upper()}.pdb"
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            target.write_bytes(r.content)
        return target

    if source_kind == "afdb":
        target = out_dir / f"AF-{source_id.upper()}.pdb"
        if not target.exists():
            api_url = f"https://alphafold.ebi.ac.uk/api/prediction/{source_id.upper()}"
            r = requests.get(api_url, timeout=60)
            r.raise_for_status()
            entries = r.json()
            if not entries or "pdbUrl" not in entries[0]:
                raise RuntimeError(f"AlphaFold DB API returned no pdbUrl for {source_id}")
            pdb_url = entries[0]["pdbUrl"]
            r2 = requests.get(pdb_url, timeout=90)
            r2.raise_for_status()
            target.write_bytes(r2.content)
        return target

    raise ValueError(f"Unknown structure source kind: {source_kind}")


def _compute_3d_geometry(
    coords_bb: np.ndarray,
    coords_cb: np.ndarray,
    coord_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute C_beta distance matrix, smooth burial CN10, HSE_up/down, and local contact order."""
    L = len(coord_mask)
    valid = coord_mask > 0.5
    diff = coords_cb[:, None, :] - coords_cb[None, :, :]
    dist = np.sqrt(np.sum(diff ** 2, axis=-1) + 1e-12).astype(np.float64)
    np.fill_diagonal(dist, 0.0)

    # Mask invalid residues with large fallback distance (50 A)
    invalid_pair = (~valid[:, None]) | (~valid[None, :])
    dist[invalid_pair] = 50.0
    np.fill_diagonal(dist, 0.0)

    idx = np.arange(L)
    seq_sep = np.abs(idx[:, None] - idx[None, :])
    non_local = (seq_sep > 2) & (~invalid_pair)

    # Smooth coordination number within 10 A (burial depth)
    sig = 1.0 / (1.0 + np.exp(np.clip(dist - 10.0, -30.0, 30.0)))
    cn10_raw = np.sum(sig * non_local, axis=1)
    max_cn = max(float(np.percentile(cn10_raw[valid], 98)) if np.any(valid) else 1.0, 1.0)
    burial = np.clip(cn10_raw / max_cn, 0.0, 1.0)

    # Half-Sphere Exposure (upper/lower along CA -> CB vector within 12 A)
    ca = coords_bb[:, 1, :]
    v_cacb = coords_cb - ca
    v_norm = np.linalg.norm(v_cacb, axis=1, keepdims=True) + 1e-8
    v_unit = v_cacb / v_norm  # (L, 3)

    ca_diff = ca[None, :, :] - ca[:, None, :]  # (L, L, 3): vector from i to j
    ca_dist = np.linalg.norm(ca_diff, axis=-1)
    within_12 = (ca_dist <= 12.0) & (seq_sep > 1) & (~invalid_pair)
    dot_proj = np.einsum("ik,ijk->ij", v_unit, ca_diff)

    hse_u_raw = np.sum(within_12 & (dot_proj >= 0.0), axis=1).astype(np.float64)
    hse_d_raw = np.sum(within_12 & (dot_proj < 0.0), axis=1).astype(np.float64)
    hse_scale = max(float(np.max(hse_u_raw + hse_d_raw)), 1.0)
    hse_up = np.clip(hse_u_raw / (0.6 * hse_scale), 0.0, 1.0)
    hse_down = np.clip(hse_d_raw / (0.6 * hse_scale), 0.0, 1.0)

    # Local contact order (mean sequence separation of contacts <= 10 A)
    contact_10 = (dist <= 10.0) & non_local
    c_cnt = np.sum(contact_10, axis=1)
    co_raw = np.sum(contact_10 * seq_sep, axis=1) / np.maximum(c_cnt, 1.0)
    co_scale = max(float(np.percentile(co_raw[valid], 98)) if np.any(valid) else 1.0, 1.0)
    contact_order = np.clip(co_raw / co_scale, 0.0, 1.0)

    # Neutral fallback values for any unmodeled crystal residues
    burial[~valid] = 0.5
    hse_up[~valid] = 0.5
    hse_down[~valid] = 0.5
    contact_order[~valid] = 0.5

    return dist, burial, hse_up, hse_down, contact_order


def ensure_scaffold_structure(
    scaffold_name: str,
    wt_seq: str,
    required_positions: Optional[Sequence[int]] = None,
    struct_dir: str | Path = "data/structures",
) -> ProteinStructure:
    """Download, align, and strictly verify the 3D structure for a wild-type scaffold."""
    if scaffold_name not in SCAFFOLD_STRUCTURE_SPECS:
        raise ValueError(f"Unknown scaffold_name: {scaffold_name}")

    root = Path(struct_dir)
    req_pos = list(required_positions) if required_positions is not None else []
    L_wt = len(wt_seq)

    best_candidate = None
    errors: List[str] = []

    for kind, src_id, pref_chain in SCAFFOLD_STRUCTURE_SPECS[scaffold_name]:
        try:
            pdb_path = download_pdb_source(kind, src_id, root)
            chains = parse_pdb_chains(pdb_path)
            if not chains:
                errors.append(f"{kind}:{src_id} parsed 0 chains")
                continue

            # Order preferred chain first, then all others by length
            chain_order = sorted(
                chains.keys(),
                key=lambda c: (0 if (pref_chain and c == pref_chain) else 1, -len(chains[c][0])),
            )
            for ch in chain_order:
                pdb_seq, bb, cb, mask = chains[ch]
                mapping, ident = align_sequence_to_chain(wt_seq, pdb_seq)
                if len(mapping) < 20 or ident < 0.70:
                    continue
                req_cov = (
                    sum(1 for p in req_pos if p in mapping) / len(req_pos)
                    if req_pos
                    else len(mapping) / L_wt
                )
                req_match = (
                    sum(1 for p in req_pos if p in mapping and pdb_seq[mapping[p]] == wt_seq[p])
                    / len(req_pos)
                    if req_pos
                    else ident
                )

                coords_bb = np.zeros((L_wt, 4, 3), dtype=np.float32)
                coords_cb = np.zeros((L_wt, 3), dtype=np.float32)
                coord_mask = np.zeros((L_wt,), dtype=np.float32)
                for wt_i, pdb_j in mapping.items():
                    coords_bb[wt_i] = bb[pdb_j]
                    coords_cb[wt_i] = cb[pdb_j]
                    coord_mask[wt_i] = mask[pdb_j]

                dist, burial, hse_up, hse_down, co = _compute_3d_geometry(
                    coords_bb, coords_cb, coord_mask
                )
                struct = ProteinStructure(
                    scaffold_name=scaffold_name,
                    source_id=f"{kind.upper()}:{src_id}:{ch}",
                    wt_seq=wt_seq,
                    coords_bb=coords_bb,
                    coords_cb=coords_cb,
                    coord_mask=coord_mask,
                    cb_dist_matrix=dist,
                    burial=burial,
                    hse_up=hse_up,
                    hse_down=hse_down,
                    contact_order=co,
                    identity_fraction=ident,
                )

                score_tuple = (req_cov, req_match, len(mapping) / L_wt, ident)
                if best_candidate is None or score_tuple > best_candidate[0]:
                    best_candidate = (score_tuple, struct)

                # Stop early as soon as we achieve 100% required-site coordinate coverage & >= 95% match
                if req_cov >= 0.999 and req_match >= 0.95:
                    return struct
        except Exception as exc:
            errors.append(f"{kind}:{src_id} -> {exc}")

    if best_candidate is not None:
        return best_candidate[1]
    raise RuntimeError(f"Failed to resolve 3D structure for {scaffold_name}: {errors}")


def load_aligned_structure(
    scaffold_name: str,
    wt_seq: str,
    required_positions: Optional[Sequence[int]] = None,
    struct_dir: str | Path = "data/structures",
) -> ProteinStructure:
    """Alias for ensure_scaffold_structure with transparent local caching."""
    return ensure_scaffold_structure(
        scaffold_name=scaffold_name,
        wt_seq=wt_seq,
        required_positions=required_positions,
        struct_dir=struct_dir,
    )


def compute_geo_physics_prior(
    aa_idx: np.ndarray,
    wt_seq: str,
    active_positions: np.ndarray,
    structure: ProteinStructure,
) -> np.ndarray:
    """Compute a zero-GPU 3D-structure-weighted biophysical substitution prior z_geo(x).

    Combines three structure-coupled terms across mutated positions:
    1. Burial-weighted BLOSUM62 evolutionary log-odds;
    2. Core hydrophobic compatibility (burial-centered Kyte-Doolittle delta);
    3. Core steric packing clash penalty (positive volume increase in buried core).
    """
    pos = np.asarray(active_positions, dtype=np.int64)
    wt_idx = np.array([AA_TO_IDX[wt_seq[p]] for p in pos], dtype=np.int64)
    burial = structure.burial[pos]  # (L_act,) in [0, 1]

    # Per-site 20-AA score lookup table: (L_act, 20)
    L_act = len(pos)
    table = np.zeros((L_act, 20), dtype=np.float64)
    for k in range(L_act):
        w = wt_idx[k]
        b = burial[k]
        # 1. Burial-weighted BLOSUM62 delta
        blosum_delta = (BLOSUM62[w, :] - BLOSUM62[w, w]) / 4.0
        term_blosum = (0.5 + b) * blosum_delta
        # 2. Hydrophobic core stability: buried sites favor hydrophobic (+), exposed favor polar (-)
        kd_delta = KYTE_DOOLITTLE_NORM - KYTE_DOOLITTLE_NORM[w]
        term_hydro = 0.45 * (b - 0.5) * kd_delta
        # 3. Steric clash penalty for bulky substitutions in buried core
        vol_inc = np.maximum(0.0, AA_VOLUME_NORM - AA_VOLUME_NORM[w])
        term_clash = -0.50 * b * vol_inc
        table[k] = term_blosum + term_hydro + term_clash
        table[k, w] = 0.0  # Exact zero for wild-type identity

    # Vectorized lookup & sum across all N variants
    n = aa_idx.shape[0]
    scores = np.zeros(n, dtype=np.float64)
    for k in range(L_act):
        scores += table[k, aa_idx[:, k]]
    return scores
