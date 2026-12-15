"""Unified protein fitness landscape container and SSMuLA combinatorial CSV loader."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import skew

from .encodings import AMINO_ACIDS, encode_aa_indices, sequences_to_indices

_VALID_AA_SET = set(AMINO_ACIDS)


@dataclass
class ProteinLandscape:
    """Unified container for both combinatorial multi-site libraries and full-length DMS."""

    name: str
    seqs: List[str]                     # Compact site-string (combinatorial) or mutant descriptor (DMS)
    y_true: np.ndarray                  # Normalized true fitness in [0, 1] (max = 1.0)
    aa_idx: np.ndarray                  # uint8 (N, L_act): AA index at each active mutated position
    active_positions: np.ndarray        # int32 (L_act,): 0-based positions in WT full sequence
    wt_seq: str = ""                    # Full wild-type protein sequence
    scaffold_name: str = ""             # Structure scaffold key (e.g. 'GB1', 'TrpB', 'avGFP')
    is_full_length_dms: bool = False
    contact_dist_matrix: Optional[np.ndarray] = None  # float64 (L_act, L_act) C_beta distance in Angstroms
    site_burial: Optional[np.ndarray] = None          # float64 (L_act,) normalized burial depth
    site_geo_features: Optional[np.ndarray] = None    # float32 (L_act, d_geo)
    X_seq: Optional[np.ndarray] = None                # Optional precomputed base sequence features (N, d_seq)
    n_add_dims: int = 0                               # Leading additive feature dimensions in X_seq
    priors: Dict[str, np.ndarray] = field(default_factory=dict)      # e.g. {'esm2', 'mpnn', 'mpnn_epi', 'geo'}
    embeddings: Dict[str, np.ndarray] = field(default_factory=dict)  # e.g. {'esm2', 'mpnn'}
    metadata: Dict[str, float] = field(default_factory=dict)

    @property
    def n_variants(self) -> int:
        return len(self.y_true)

    @property
    def n_sites(self) -> int:
        return int(self.aa_idx.shape[1])

    def get_base_features(self, encoding: str = "onehot_georgiev") -> Tuple[np.ndarray, int]:
        if self.X_seq is not None:
            return self.X_seq, self.n_add_dims
        X, n_add = encode_aa_indices(self.aa_idx, encoding=encoding)
        self.X_seq = X
        self.n_add_dims = n_add
        return X, n_add


def _find_columns(df: pd.DataFrame) -> Tuple[str, str]:
    seq_candidates = ["AAs", "Combo", "combo", "Variants", "variants", "mutant", "sequence", "seq"]
    fit_candidates = ["fitness", "Fitness", "scale2max", "y", "score", "Activity", "activity"]

    seq_col = next((c for c in seq_candidates if c in df.columns), None)
    if seq_col is None:
        seq_col = next((c for c in df.columns if df[c].dtype == object), None)

    fit_col = next((c for c in fit_candidates if c in df.columns), None)
    if fit_col is None:
        num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        if num_cols:
            fit_col = num_cols[-1]

    if seq_col is None or fit_col is None:
        raise ValueError(f"Could not infer sequence/fitness columns from {list(df.columns)}")
    return seq_col, fit_col


def compute_landscape_diagnostics(aa_idx: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    """Compute zero-inflation, skewness, and non-additive epistasis fraction."""
    n, L = aa_idx.shape
    frac_zero = float(np.mean(y <= 1e-6))
    frac_lt_01 = float(np.mean(y <= 0.01))
    frac_lt_05 = float(np.mean(y <= 0.05))
    y_skew = float(skew(y)) if np.std(y) > 1e-12 else 0.0

    # Measure empirical epistasis = 1 - R^2 of an additive OLS model (on <= 25,000 variants)
    if n > 25000:
        rng = np.random.default_rng(0)
        sub = rng.choice(n, size=25000, replace=False)
        sub_idx = aa_idx[sub]
        y_sub = y[sub]
    else:
        sub_idx = aa_idx
        y_sub = y

    if L <= 80:
        X_oh, _ = encode_aa_indices(sub_idx, "onehot")
        X_aug = np.hstack([X_oh, np.ones((len(y_sub), 1), dtype=np.float32)])
        # Small ridge for full-rank stability on DMS
        A = X_aug.T @ X_aug + 1e-4 * np.eye(X_aug.shape[1], dtype=np.float64)
        b = X_aug.T @ y_sub.astype(np.float64)
        coef = np.linalg.solve(A, b)
        y_hat = X_aug @ coef
        ss_res = float(np.sum((y_sub - y_hat) ** 2))
        ss_tot = float(np.sum((y_sub - y_sub.mean()) ** 2))
        r2_add = max(0.0, 1.0 - ss_res / max(ss_tot, 1e-12))
    else:
        r2_add = float("nan")

    return {
        "n_variants": float(n),
        "n_sites": float(L),
        "frac_exact_zero": frac_zero,
        "frac_near_zero_01": frac_lt_01,
        "frac_near_zero_05": frac_lt_05,
        "mean_fitness": float(np.mean(y)),
        "q99_fitness": float(np.quantile(y, 0.99)),
        "skewness": y_skew,
        "additive_r2": r2_add,
        "epistasis_fraction": (1.0 - r2_add) if np.isfinite(r2_add) else float("nan"),
    }


def load_landscape_csv(
    csv_path: str | Path,
    name: Optional[str] = None,
    wt_seq: str = "",
    scaffold_name: str = "",
    active_positions: Optional[List[int]] = None,
) -> ProteinLandscape:
    """Load and clean a combinatorially complete SSMuLA protein landscape CSV."""
    path = Path(csv_path)
    df = pd.read_csv(path)
    seq_col, fit_col = _find_columns(df)

    raw_seqs = df[seq_col].astype(str).str.strip().str.upper()
    raw_y = pd.to_numeric(df[fit_col], errors="coerce")

    valid_mask = raw_y.notna() & np.isfinite(raw_y)
    lengths = raw_seqs[valid_mask].str.len()
    modal_len = int(lengths.mode().iloc[0])

    canonical_mask = (
        valid_mask
        & (raw_seqs.str.len() == modal_len)
        & raw_seqs.apply(lambda s: all(ch in _VALID_AA_SET for ch in s))
    )

    df_clean = pd.DataFrame({
        "seq": raw_seqs[canonical_mask].values,
        "y": raw_y[canonical_mask].values.astype(np.float64),
    }).groupby("seq", as_index=False)["y"].mean()

    seqs = df_clean["seq"].tolist()
    y = df_clean["y"].values.astype(np.float64)
    # Normalize strictly to [0, 1] (clip negative assay floor to 0, scale by max)
    y = np.maximum(y, 0.0)
    y_max = float(np.max(y))
    if y_max > 0:
        y = y / y_max

    aa_idx = sequences_to_indices(seqs)
    if active_positions is None:
        pos_arr = np.arange(modal_len, dtype=np.int32)
    else:
        pos_arr = np.asarray(active_positions, dtype=np.int32)

    ls_name = name or path.stem
    meta = compute_landscape_diagnostics(aa_idx, y)
    return ProteinLandscape(
        name=ls_name,
        seqs=seqs,
        y_true=y,
        aa_idx=aa_idx,
        active_positions=pos_arr,
        wt_seq=wt_seq,
        scaffold_name=scaffold_name or ls_name,
        is_full_length_dms=False,
        metadata=meta,
    )
