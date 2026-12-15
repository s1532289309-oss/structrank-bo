"""Full-length multi-mutant ProteinGym DMS loader and wild-type sequence context mapping."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import requests
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD

from .encodings import AA_TO_IDX, AMINO_ACIDS, GEORGIEV_NORM
from .landscapes import ProteinLandscape, compute_landscape_diagnostics

PROTEINGYM_BASE_URL = "https://huggingface.co/datasets/ICML2022/ProteinGym/resolve/main"
PROTEINGYM_REF_URL = f"{PROTEINGYM_BASE_URL}/ProteinGym_reference_file_substitutions.csv"

PROTEINGYM_BENCHMARKS: Dict[str, Dict[str, object]] = {
    "avGFP": {
        "dms_id": "GFP_AEQVI_Sarkisyan_2016",
        "transform": "exp10_bg",
        "bg_cutoff": 2.0,
        "scaffold": "avGFP",
        "description": "Aequorea victoria GFP fluorescence (L=238, N=51,714, up to 15 mutations)",
    },
    "AAV2": {
        "dms_id": "CAPSD_AAV2S_Sinai_substitutions_2021",
        "transform": "linear_bg",
        "bg_cutoff": -1.2,
        "scaffold": "AAV2",
        "description": "AAV2 VP1 capsid packaging viability (L=735, 28 mutated sites, N=42,328)",
    },
    "Pab1": {
        "dms_id": "PABP_YEAST_Melamed_2013",
        "transform": "linear_bg",
        "bg_cutoff": 0.3,
        "scaffold": "Pab1",
        "description": "Yeast Pab1 RRM2 mRNA binding (L=577, 75 mutated sites, N=37,708)",
    },
}

# Wild-type FASTA stem and exact 0-based mutated positions for SSMuLA landscapes
SSMU_WT_SPECS: Dict[str, Tuple[str, List[int]]] = {
    "GB1": ("GB1", [38, 39, 40, 53]),
    "TEV": ("TEV", [145, 147, 166, 169]),
    "TrpB4": ("TrpB", [182, 183, 226, 227]),
    "TrpB3A": ("TrpB", [103, 104, 105]),
    "TrpB3B": ("TrpB", [104, 105, 106]),
    "TrpB3C": ("TrpB", [105, 106, 107]),
    "TrpB3D": ("TrpB", [116, 117, 118]),
    "T7": ("T7", [747, 755, 757]),
}

_MUT_TOKEN_RE = re.compile(r"^([A-Z])(\d+)([A-Z\*])$")


@dataclass
class WildTypeContext:
    """Wild-type full sequence, scaffold key, and optional fixed mutated positions."""

    name: str
    scaffold_name: str
    wt_seq: str
    mut_positions_0based: Optional[List[int]] = None


def read_fasta_sequence(fasta_path: str | Path) -> str:
    lines = Path(fasta_path).read_text(encoding="utf-8").strip().splitlines()
    return "".join(line.strip().upper() for line in lines if not line.startswith(">"))


def download_proteingym_files(
    out_dir: str | Path = "data/proteingym",
    names: Sequence[str] = ("avGFP", "AAV2", "Pab1"),
) -> Dict[str, Path]:
    """Download official ProteinGym reference CSV and DMS substitution CSVs."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    sess = requests.Session()

    ref_path = root / "reference_substitutions.csv"
    if not ref_path.exists():
        r = sess.get(PROTEINGYM_REF_URL, timeout=60)
        r.raise_for_status()
        ref_path.write_bytes(r.content)

    paths: Dict[str, Path] = {}
    for short in names:
        if short not in PROTEINGYM_BENCHMARKS:
            raise ValueError(f"Unknown ProteinGym benchmark alias: {short}")
        dms_id = str(PROTEINGYM_BENCHMARKS[short]["dms_id"])
        target = root / f"{short}.csv"
        if not target.exists():
            url = f"{PROTEINGYM_BASE_URL}/ProteinGym_substitutions/{dms_id}.csv"
            r = sess.get(url, timeout=120)
            r.raise_for_status()
            target.write_bytes(r.content)
        paths[short] = target
    return paths


def get_proteingym_wt_sequence(
    short_name: str,
    proteingym_dir: str | Path = "data/proteingym",
) -> str:
    ref_path = Path(proteingym_dir) / "reference_substitutions.csv"
    if not ref_path.exists():
        download_proteingym_files(proteingym_dir, names=())
    df_ref = pd.read_csv(ref_path)
    dms_id = str(PROTEINGYM_BENCHMARKS[short_name]["dms_id"])
    row = df_ref[df_ref["DMS_id"] == dms_id].iloc[0]
    return str(row["target_seq"]).strip().upper()


def get_wt_context(
    dataset_name: str,
    fasta_dir: str | Path = "data/fastas",
    proteingym_dir: str | Path = "data/proteingym",
) -> WildTypeContext:
    """Resolve full wild-type FASTA sequence and scaffold name for any benchmark dataset."""
    if dataset_name in PROTEINGYM_BENCHMARKS:
        wt_seq = get_proteingym_wt_sequence(dataset_name, proteingym_dir=proteingym_dir)
        scaffold = str(PROTEINGYM_BENCHMARKS[dataset_name]["scaffold"])
        return WildTypeContext(
            name=dataset_name,
            scaffold_name=scaffold,
            wt_seq=wt_seq,
            mut_positions_0based=None,
        )
    if dataset_name in SSMU_WT_SPECS:
        scaffold, mut_pos = SSMU_WT_SPECS[dataset_name]
        fa_path = Path(fasta_dir) / f"{scaffold}.fasta"
        if not fa_path.exists():
            raise FileNotFoundError(
                f"Missing wild-type FASTA {fa_path}. Run scripts/prepare_data.py first."
            )
        wt_seq = read_fasta_sequence(fa_path)
        return WildTypeContext(
            name=dataset_name,
            scaffold_name=scaffold,
            wt_seq=wt_seq,
            mut_positions_0based=list(mut_pos),
        )
    raise ValueError(f"Unknown dataset name: {dataset_name}")


def parse_mutation_tuples(mutant_str: str) -> List[Tuple[int, str]]:
    """Parse 'K3R:V55A' into list of (0-based position, mutant_aa)."""
    if not mutant_str or mutant_str == "WT":
        return []
    out: List[Tuple[int, str]] = []
    for tok in str(mutant_str).strip().split(":"):
        m = _MUT_TOKEN_RE.match(tok.strip())
        if m is None:
            return []
        _, pos_str, mut_aa = m.groups()
        if mut_aa not in AA_TO_IDX:
            return []
        out.append((int(pos_str) - 1, mut_aa))
    return out


def load_proteingym_landscape(
    short_name: str,
    proteingym_dir: str | Path = "data/proteingym",
    svd_dim: int = 64,
) -> ProteinLandscape:
    """Load a full-length ProteinGym DMS dataset into a unified ProteinLandscape.

    Constructs:
    - Exact normalized wet-lab fitness in [0, 1] matching assay background gates;
    - Exact compact `aa_idx` (N, L_act) over all active mutated sites in WT;
    - Compact dense base sequence features `X_seq` (additive delta one-hot SVD + Georgiev mutation delta).
    """
    if short_name not in PROTEINGYM_BENCHMARKS:
        raise ValueError(f"Unknown ProteinGym alias: {short_name}")

    spec = PROTEINGYM_BENCHMARKS[short_name]
    csv_path = Path(proteingym_dir) / f"{short_name}.csv"
    if not csv_path.exists():
        download_proteingym_files(proteingym_dir, names=(short_name,))

    wt_seq = get_proteingym_wt_sequence(short_name, proteingym_dir=proteingym_dir)
    L_wt = len(wt_seq)
    df = pd.read_csv(csv_path)

    mut_col = "mutant" if "mutant" in df.columns else df.columns[0]
    score_col = "DMS_score" if "DMS_score" in df.columns else "fitness"

    parsed_muts: List[List[Tuple[int, str]]] = []
    mut_strs: List[str] = []
    raw_scores: List[float] = []
    active_pos_set = set()

    for m_str, sc in zip(df[mut_col].astype(str), pd.to_numeric(df[score_col], errors="coerce")):
        if not np.isfinite(sc):
            continue
        tuples = parse_mutation_tuples(m_str)
        if not tuples:
            continue
        if any(pos < 0 or pos >= L_wt for pos, _ in tuples):
            continue
        parsed_muts.append(tuples)
        mut_strs.append(m_str)
        raw_scores.append(float(sc))
        for pos, _ in tuples:
            active_pos_set.add(pos)

    raw_y = np.asarray(raw_scores, dtype=np.float64)
    transform = str(spec["transform"])
    bg_cutoff = float(spec["bg_cutoff"])

    if transform == "exp10_bg":
        # Fluorescence above dark autofluorescence gate
        lin = np.maximum(0.0, np.power(10.0, raw_y) - np.power(10.0, bg_cutoff))
        y = lin / max(float(np.max(lin)), 1e-12)
    elif transform == "linear_bg":
        lin = np.maximum(0.0, raw_y - bg_cutoff)
        y = lin / max(float(np.max(lin)), 1e-12)
    else:
        y = raw_y - float(np.min(raw_y))
        y = y / max(float(np.max(y)), 1e-12)

    active_positions = np.array(sorted(active_pos_set), dtype=np.int32)
    pos_to_col = {int(p): c for c, p in enumerate(active_positions)}
    n_var = len(mut_strs)
    L_act = len(active_positions)

    # Initialize aa_idx with wild-type residue at each active position
    wt_act_idx = np.array([AA_TO_IDX[wt_seq[p]] for p in active_positions], dtype=np.uint8)
    aa_idx = np.broadcast_to(wt_act_idx[None, :], (n_var, L_act)).copy()

    # Also build sparse mutation indicator matrix for fast base features
    rows_sp: List[int] = []
    cols_sp: List[int] = []
    vals_sp: List[float] = []
    geo_delta = np.zeros((n_var, GEORGIEV_NORM.shape[1]), dtype=np.float32)
    n_muts = np.zeros((n_var, 1), dtype=np.float32)

    for i, tuples in enumerate(parsed_muts):
        n_muts[i, 0] = float(len(tuples))
        for pos, mut_aa in tuples:
            col = pos_to_col[pos]
            m_idx = AA_TO_IDX[mut_aa]
            w_idx = int(wt_act_idx[col])
            aa_idx[i, col] = m_idx
            rows_sp.append(i)
            cols_sp.append(col * 20 + m_idx)
            vals_sp.append(1.0)
            geo_delta[i] += (GEORGIEV_NORM[m_idx] - GEORGIEV_NORM[w_idx]).astype(np.float32)

    # Compact base representation for baselines & residual kernel:
    # TruncatedSVD of sparse mutation one-hot + summed Georgiev delta + mutation count
    X_sparse = csr_matrix(
        (vals_sp, (rows_sp, cols_sp)),
        shape=(n_var, L_act * 20),
        dtype=np.float32,
    )
    eff_dim = min(svd_dim, X_sparse.shape[1] - 1, n_var - 1)
    svd = TruncatedSVD(n_components=eff_dim, random_state=0)
    X_svd = svd.fit_transform(X_sparse).astype(np.float32)
    # Normalize blocks to comparable scale
    X_svd = X_svd / (np.std(X_svd) + 1e-6)
    geo_delta = geo_delta / (np.std(geo_delta) + 1e-6)
    n_muts_z = (n_muts - n_muts.mean()) / (n_muts.std() + 1e-6)
    X_seq = np.hstack([X_svd, geo_delta, n_muts_z]).astype(np.float32)

    meta = compute_landscape_diagnostics(aa_idx, y)
    meta["wt_length"] = float(L_wt)
    meta["mean_n_mutations"] = float(np.mean(n_muts))

    return ProteinLandscape(
        name=short_name,
        seqs=mut_strs,
        y_true=y,
        aa_idx=aa_idx,
        active_positions=active_positions,
        wt_seq=wt_seq,
        scaffold_name=str(spec["scaffold"]),
        is_full_length_dms=True,
        X_seq=X_seq,
        n_add_dims=eff_dim,
        metadata=meta,
    )
