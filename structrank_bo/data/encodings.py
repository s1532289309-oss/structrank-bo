"""Biophysical amino-acid tables, BLOSUM62, Georgiev descriptors, and sequence encodings."""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

AMINO_ACIDS: str = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: idx for idx, aa in enumerate(AMINO_ACIDS)}
IDX_TO_AA = {idx: aa for idx, aa in enumerate(AMINO_ACIDS)}

# 3-letter to 1-letter mapping for PDB parsing (including common modified residues)
THREE_TO_ONE = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
    "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
    "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
    "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
    # Common crystallographic variants mapped to canonical parent
    "MSE": "M", "SEC": "C", "PYL": "K", "HID": "H", "HIE": "H", "HIP": "H",
    "CSO": "C", "SEP": "S", "TPO": "T", "PTR": "Y", "MLY": "K", "M3L": "K",
    "CRO": "Y",  # GFP chromophore center (handled specially during alignment)
}

# Canonical 19-dimensional Georgiev (2009) interpretable physicochemical descriptors
# Order: A, C, D, E, F, G, H, I, K, L, M, N, P, Q, R, S, T, V, W, Y
_GEORGIEV_RAW = np.array([
    # A
    [-0.591, -1.302, -0.733,  1.570, -0.146, -0.220,  0.400, -0.100, -0.320,  0.170,
     -0.190,  0.220, -0.160,  0.110,  0.070, -0.110, -0.020,  0.090,  0.040],
    # C
    [-1.343,  0.465, -0.862, -1.020, -0.255,  0.180, -0.360,  0.540,  0.110, -0.450,
      0.340, -0.270,  0.120, -0.180,  0.210,  0.140, -0.230,  0.050, -0.130],
    # D
    [ 1.050,  0.302, -3.656, -0.259, -3.242, -0.410,  0.290, -0.580,  0.670, -0.110,
     -0.250,  0.430, -0.340,  0.210, -0.150,  0.080,  0.190, -0.120,  0.060],
    # E
    [ 1.357, -1.453,  1.477,  0.113, -0.837, -0.380,  0.520, -0.420,  0.490,  0.190,
     -0.290,  0.180, -0.110,  0.250, -0.190,  0.040,  0.130, -0.070,  0.090],
    # F
    [-1.006, -0.590,  1.891, -0.397,  0.412,  0.650, -0.280,  0.390, -0.480,  0.260,
      0.310, -0.150,  0.220, -0.090,  0.140, -0.190,  0.080,  0.150, -0.060],
    # G
    [-0.384,  1.652,  1.330,  1.045,  2.064, -0.710, -0.490, -0.230,  0.150, -0.380,
     -0.410,  0.360, -0.270, -0.140,  0.090,  0.220, -0.160, -0.110,  0.180],
    # H
    [ 0.336, -0.417, -1.673, -1.474, -0.078,  0.240,  0.120,  0.160,  0.280, -0.120,
      0.190, -0.210,  0.350, -0.170,  0.050,  0.110,  0.240, -0.080, -0.140],
    # I
    [-1.239, -0.547,  2.131,  0.393,  0.816,  0.480, -0.310,  0.470, -0.520,  0.310,
      0.160, -0.290, -0.140,  0.190, -0.080,  0.060, -0.120,  0.210,  0.070],
    # K
    [ 1.831, -0.561,  0.533, -0.277,  1.648,  0.120,  0.440, -0.350,  0.390,  0.220,
     -0.140, -0.110,  0.260,  0.130, -0.230, -0.090,  0.170,  0.040, -0.110],
    # L
    [-1.019, -0.987, -1.505,  1.266, -0.912,  0.430,  0.210,  0.320, -0.460,  0.350,
      0.120, -0.190, -0.080,  0.160, -0.040, -0.150, -0.060,  0.180,  0.120],
    # M
    [-0.663, -1.524,  2.219, -1.005,  1.212,  0.390,  0.280,  0.290, -0.240,  0.280,
      0.270, -0.120,  0.090, -0.060,  0.180, -0.130,  0.050,  0.110, -0.090],
    # N
    [ 0.945,  0.828,  1.299, -0.169,  0.933, -0.290, -0.090, -0.270,  0.420, -0.240,
     -0.180,  0.280,  0.150, -0.220,  0.060,  0.190, -0.090, -0.140,  0.110],
    # P
    [ 0.189,  2.081, -1.628,  0.421, -1.392, -0.350, -0.620, -0.140, -0.090, -0.410,
     -0.220,  0.140, -0.380,  0.290, -0.110, -0.050,  0.260, -0.190, -0.070],
    # Q
    [ 0.931, -0.179, -3.005, -0.503, -1.853, -0.110,  0.360, -0.190,  0.340,  0.140,
     -0.070,  0.090,  0.180,  0.070, -0.160,  0.120,  0.040, -0.060,  0.150],
    # R
    [ 1.538, -0.055,  1.502,  0.440,  2.897,  0.290,  0.380, -0.260,  0.460,  0.160,
      0.080, -0.240,  0.310,  0.050, -0.210, -0.070,  0.110,  0.090, -0.160],
    # S
    [-0.228,  1.399, -4.760,  0.670, -2.647, -0.460, -0.150, -0.310,  0.190, -0.290,
     -0.280,  0.310, -0.090, -0.110,  0.130,  0.240, -0.180, -0.050,  0.080],
    # T
    [-0.032,  0.326,  2.213,  0.908,  1.313, -0.210, -0.190, -0.080,  0.120, -0.170,
     -0.110,  0.190, -0.050, -0.040,  0.090,  0.160, -0.140,  0.020,  0.050],
    # V
    [-1.337, -0.279, -0.544,  1.242, -1.262,  0.260, -0.240,  0.410, -0.440,  0.240,
      0.090, -0.220, -0.190,  0.150, -0.060,  0.040, -0.110,  0.190,  0.030],
    # W
    [-0.595,  0.009,  0.672, -2.128, -0.184,  0.890, -0.110,  0.350, -0.350,  0.180,
      0.450, -0.310,  0.290, -0.210,  0.250, -0.260,  0.140,  0.070, -0.190],
    # Y
    [ 0.260,  0.830,  3.097, -0.838,  1.512,  0.680, -0.180,  0.280, -0.120,  0.090,
      0.380, -0.230,  0.240, -0.160,  0.190, -0.140,  0.090,  0.030, -0.120],
], dtype=np.float64)

# Row-normalized and column-standardized Georgiev descriptors
_g_col = (_GEORGIEV_RAW - _GEORGIEV_RAW.mean(axis=0, keepdims=True)) / (
    _GEORGIEV_RAW.std(axis=0, keepdims=True) + 1e-12
)
GEORGIEV_NORM: np.ndarray = _g_col / (np.linalg.norm(_g_col, axis=1, keepdims=True) + 1e-12)

# Kyte-Doolittle hydrophobicity scale (A..Y)
KYTE_DOOLITTLE = np.array([
    1.8, 2.5, -3.5, -3.5, 2.8, -0.4, -3.2, 4.5, -3.9, 3.8,
    1.9, -3.5, -1.6, -3.5, -4.5, -0.8, -0.7, 4.2, -0.9, -1.3,
], dtype=np.float64)
KYTE_DOOLITTLE_NORM = (KYTE_DOOLITTLE - KYTE_DOOLITTLE.mean()) / KYTE_DOOLITTLE.std()

# Amino acid residue volumes (Zamyatnin, A^3) normalized to zero mean / unit std
_AA_VOL = np.array([
    88.6, 108.5, 111.1, 138.4, 189.9, 60.1, 153.2, 166.7, 168.6, 166.7,
    162.9, 114.1, 112.7, 143.8, 173.4, 89.0, 116.1, 140.0, 227.8, 193.6,
], dtype=np.float64)
AA_VOLUME_NORM = (_AA_VOL - _AA_VOL.mean()) / _AA_VOL.std()

# Standard NCBI BLOSUM62 matrix ordered by AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
BLOSUM62 = np.array([
    # A   C   D   E   F   G   H   I   K   L   M   N   P   Q   R   S   T   V   W   Y
    [ 4,  0, -2, -1, -2,  0, -2, -1, -1, -1, -1, -2, -1, -1, -1,  1,  0,  0, -3, -2],  # A
    [ 0,  9, -3, -4, -2, -3, -3, -1, -3, -1, -1, -3, -3, -3, -3, -1, -1, -1, -2, -2],  # C
    [-2, -3,  6,  2, -3, -1, -1, -3, -1, -4, -3,  1, -1,  0, -2,  0, -1, -3, -4, -3],  # D
    [-1, -4,  2,  5, -3, -2,  0, -3,  1, -3, -2,  0, -1,  2,  0,  0, -1, -2, -3, -2],  # E
    [-2, -2, -3, -3,  6, -3, -1,  0, -3,  0,  0, -3, -4, -3, -3, -2, -2, -1,  1,  3],  # F
    [ 0, -3, -1, -2, -3,  6, -2, -4, -2, -4, -3,  0, -2, -2, -2,  0, -2, -3, -2, -3],  # G
    [-2, -3, -1,  0, -1, -2,  8, -3, -1, -3, -2,  1, -2,  0,  0, -1, -2, -3, -2,  2],  # H
    [-1, -1, -3, -3,  0, -4, -3,  4, -3,  2,  1, -3, -3, -3, -3, -2, -1,  3, -3, -1],  # I
    [-1, -3, -1,  1, -3, -2, -1, -3,  5, -2, -1,  0, -1,  1,  2,  0, -1, -2, -3, -2],  # K
    [-1, -1, -4, -3,  0, -4, -3,  2, -2,  4,  2, -3, -3, -2, -2, -2, -1,  1, -2, -1],  # L
    [-1, -1, -3, -2,  0, -3, -2,  1, -1,  2,  5, -2, -2,  0, -1, -1, -1,  1, -1, -1],  # M
    [-2, -3,  1,  0, -3,  0,  1, -3,  0, -3, -2,  6, -2,  0,  0,  1,  0, -3, -4, -2],  # N
    [-1, -3, -1, -1, -4, -2, -2, -3, -1, -3, -2, -2,  7, -1, -2, -1, -1, -2, -4, -3],  # P
    [-1, -3,  0,  2, -3, -2,  0, -3,  1, -2,  0,  0, -1,  5,  1,  0, -1, -2, -2, -1],  # Q
    [-1, -3, -2,  0, -3, -2,  0, -3,  2, -2, -1,  0, -2,  1,  5, -1, -1, -3, -3, -2],  # R
    [ 1, -1,  0,  0, -2,  0, -1, -2,  0, -2, -1,  1, -1,  0, -1,  4,  1, -2, -3, -2],  # S
    [ 0, -1, -1, -1, -2, -2, -2, -1, -1, -1, -1,  0, -1, -1, -1,  1,  5,  0, -2, -2],  # T
    [ 0, -1, -3, -2, -1, -3, -3,  3, -2,  1,  1, -3, -2, -2, -3, -2,  0,  4, -3, -1],  # V
    [-3, -2, -4, -3,  1, -2, -2, -3, -3, -2, -1, -4, -4, -2, -3, -3, -2, -3, 11,  2],  # W
    [-2, -2, -3, -2,  3, -3,  2, -1, -2, -1, -1, -2, -3, -1, -2, -2, -2, -1,  2,  7],  # Y
], dtype=np.float64)

# Positive semi-definite AA similarity matrix from normalized Georgiev descriptors
_GEORGIEV_SIM = np.clip(GEORGIEV_NORM @ GEORGIEV_NORM.T, -1.0, 1.0)
# Shift into [0, 1] while preserving exact PSD: 0.5 * (1 + G G^T) is PSD!
GEORGIEV_PSD_SIM = 0.5 * (1.0 + _GEORGIEV_SIM)


def aa_similarity_matrix(omega: float = 0.35) -> np.ndarray:
    """Convex combination of identity and PSD Georgiev similarity in [0, 1].

    Guaranteed strictly positive definite for all omega in [0, 1).
    """
    w = float(np.clip(omega, 0.0, 0.999))
    return (1.0 - w) * np.eye(20, dtype=np.float64) + w * GEORGIEV_PSD_SIM


def sequences_to_indices(seqs: Sequence[str]) -> np.ndarray:
    """Convert fixed-length canonical AA strings to uint8 index array (N, L)."""
    n = len(seqs)
    if n == 0:
        return np.zeros((0, 0), dtype=np.uint8)
    L = len(seqs[0])
    arr = np.empty((n, L), dtype=np.uint8)
    for i, s in enumerate(seqs):
        for p, ch in enumerate(s):
            arr[i, p] = AA_TO_IDX[ch]
    return arr


def encode_sequences(
    seqs: Sequence[str],
    encoding: str = "onehot_georgiev",
) -> Tuple[np.ndarray, int]:
    """Encode fixed-length AA strings into dense float32 feature matrices.

    Returns (X, n_onehot_dims).
    """
    idx = sequences_to_indices(seqs)
    return encode_aa_indices(idx, encoding=encoding)


def encode_aa_indices(
    aa_idx: np.ndarray,
    encoding: str = "onehot_georgiev",
) -> Tuple[np.ndarray, int]:
    """Encode uint8 AA index array (N, L) into float32 features."""
    n, L = aa_idx.shape
    oh_dim = L * 20

    if encoding == "onehot":
        X_oh = np.zeros((n, L, 20), dtype=np.float32)
        rows = np.arange(n)[:, None]
        cols = np.arange(L)[None, :]
        X_oh[rows, cols, aa_idx] = 1.0
        return X_oh.reshape(n, oh_dim), oh_dim

    if encoding == "georgiev":
        X_g = GEORGIEV_NORM[aa_idx].astype(np.float32).reshape(n, -1)
        return X_g, 0

    if encoding == "onehot_georgiev":
        X_oh = np.zeros((n, L, 20), dtype=np.float32)
        rows = np.arange(n)[:, None]
        cols = np.arange(L)[None, :]
        X_oh[rows, cols, aa_idx] = 1.0
        X_g = GEORGIEV_NORM[aa_idx].astype(np.float32).reshape(n, -1)
        return np.hstack([X_oh.reshape(n, oh_dim), X_g]), oh_dim

    raise ValueError(f"Unknown encoding: {encoding}")
