"""Extract and cache ESM-2 (650M) + ProteinMPNN (v_48_020) + 3D PDB geometry features
for all 10 real wet-lab protein fitness benchmarks on local CUDA GPU.
"""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from structrank_bo.data.dms_loader import (
    PROTEINGYM_BENCHMARKS,
    SSMU_WT_SPECS,
    get_wt_context,
    load_proteingym_landscape,
)
from structrank_bo.data.esm_extractor import ESM2Extractor
from structrank_bo.data.landscapes import ProteinLandscape, load_landscape_csv
from structrank_bo.data.mpnn_extractor import ProteinMPNNExtractor
from structrank_bo.data.structures import compute_geo_physics_prior, load_aligned_structure

ALL_DATASETS = [
    "GB1", "TrpB4", "TEV", "T7", "TrpB3A", "TrpB3C", "TrpB3D",
    "avGFP", "AAV2", "Pab1",
]


def _ndcg_at_k(y_true: np.ndarray, score: np.ndarray, k: int = 100) -> float:
    k_eff = min(k, len(y_true))
    order = np.argsort(-score)[:k_eff]
    ideal = np.argsort(-y_true)[:k_eff]
    discounts = 1.0 / np.log2(np.arange(2, k_eff + 2))
    dcg = float(np.sum(y_true[order] * discounts))
    idcg = float(np.sum(y_true[ideal] * discounts))
    return dcg / max(idcg, 1e-12)


def _top_k_mean(y_true: np.ndarray, score: np.ndarray, k: int = 32) -> float:
    order = np.argsort(-score)[: min(k, len(y_true))]
    return float(np.mean(y_true[order]))


def _rank_zscore(x: np.ndarray) -> np.ndarray:
    """Robust z-score standardization for combining zero-shot diagnostics."""
    x = np.asarray(x, dtype=np.float64)
    return (x - np.mean(x)) / (np.std(x) + 1e-8)


def load_raw_landscape(dataset: str, data_dir: Path) -> ProteinLandscape:
    fa_dir = data_dir / "fastas"
    ls_dir = data_dir / "landscapes"
    pg_dir = data_dir / "proteingym"
    if dataset in PROTEINGYM_BENCHMARKS:
        return load_proteingym_landscape(dataset, proteingym_dir=pg_dir)
    ctx = get_wt_context(dataset, fasta_dir=fa_dir, proteingym_dir=pg_dir)
    return load_landscape_csv(
        ls_dir / f"{dataset}.csv",
        name=dataset,
        wt_seq=ctx.wt_seq,
        scaffold_name=ctx.scaffold_name,
        active_positions=ctx.mut_positions_0based,
    )


def load_cached_landscape(
    dataset: str,
    data_dir: str | Path = "data",
) -> ProteinLandscape:
    """Load a ProteinLandscape populated with cached 3D structure + ESM-2 + ProteinMPNN multimodal data."""
    root = Path(data_dir)
    ls = load_raw_landscape(dataset, root)
    cache_path = root / "cache" / f"{dataset}_multimodal.npz"
    if not cache_path.exists():
        raise FileNotFoundError(
            f"Missing multimodal cache {cache_path}. Run scripts/extract_multimodal.py first."
        )
    npz = np.load(cache_path)
    ls.contact_dist_matrix = npz["contact_dist_matrix"].astype(np.float64)
    ls.site_burial = npz["site_burial"].astype(np.float64)
    ls.site_geo_features = npz["site_geo_features"].astype(np.float32)
    z_mpnn = npz["z_mpnn"].astype(np.float64)
    z_mpnn_epi = npz["z_mpnn_epi"].astype(np.float64)
    ls.priors = {
        "esm2": npz["z_esm2"].astype(np.float64),
        "mpnn": z_mpnn,
        "mpnn_epi": z_mpnn_epi,
        "mpnn_full": z_mpnn + z_mpnn_epi,
        "geo": npz["z_geo"].astype(np.float64),
    }
    ls.embeddings = {
        "esm2": npz["phi_esm2"].astype(np.float32),
        "mpnn": npz["phi_mpnn"].astype(np.float32),
    }
    return ls


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract and cache multimodal ESM-2 + ProteinMPNN + 3D features.")
    parser.add_argument("--data_dir", type=Path, default=Path("data"))
    parser.add_argument("--results_dir", type=Path, default=Path("results/multimodal_diagnostics"))
    parser.add_argument("--datasets", nargs="+", default=ALL_DATASETS)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--esm_model", type=str, default="esm2_t33_650M_UR50D")
    args = parser.parse_args()

    cache_dir = args.data_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    st_dir = args.data_dir / "structures"

    # Determine which datasets need extraction
    to_run = [
        d for d in args.datasets
        if args.force or not (cache_dir / f"{d}_multimodal.npz").exists()
    ]

    if to_run:
        t_start = time.perf_counter()
        print(f"[extract_multimodal] Initializing ProteinMPNN (v_48_020) and ESM-2 ({args.esm_model})...", flush=True)
        mpnn_ext = ProteinMPNNExtractor(weights_dir=args.data_dir / "weights")
        esm_ext = ESM2Extractor(model_name=args.esm_model)

        for d in to_run:
            print(f"\n>>> Extracting multimodal priors & embeddings for {d} ...", flush=True)
            ls = load_raw_landscape(d, args.data_dir)
            st = load_aligned_structure(
                ls.scaffold_name,
                ls.wt_seq,
                required_positions=ls.active_positions,
                struct_dir=st_dir,
            )
            dist_mat = st.sub_distance_matrix(ls.active_positions)
            site_geo = st.site_geo_matrix(ls.active_positions)
            site_burial = st.burial[ls.active_positions]
            z_geo = compute_geo_physics_prior(ls.aa_idx, ls.wt_seq, ls.active_positions, st)

            z_mpnn, z_mpnn_epi, phi_mpnn = mpnn_ext.extract_for_landscape(
                structure=st,
                active_positions=ls.active_positions,
                aa_idx=ls.aa_idx,
                is_full_length_dms=ls.is_full_length_dms,
                embed_dim=32,
            )
            z_esm2, phi_esm2 = esm_ext.extract_for_landscape(
                wt_seq=ls.wt_seq,
                active_positions=ls.active_positions,
                aa_idx=ls.aa_idx,
                is_full_length_dms=ls.is_full_length_dms,
                embed_dim=32,
            )

            out_npz = cache_dir / f"{d}_multimodal.npz"
            np.savez_compressed(
                out_npz,
                contact_dist_matrix=dist_mat.astype(np.float32),
                site_burial=site_burial.astype(np.float32),
                site_geo_features=site_geo.astype(np.float32),
                z_geo=z_geo.astype(np.float32),
                z_mpnn=z_mpnn.astype(np.float32),
                z_mpnn_epi=z_mpnn_epi.astype(np.float32),
                z_esm2=z_esm2.astype(np.float32),
                phi_mpnn=phi_mpnn.astype(np.float32),
                phi_esm2=phi_esm2.astype(np.float32),
            )
            print(f"    Saved {out_npz} ({out_npz.stat().st_size / 1e6:.2f} MB)", flush=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        del mpnn_ext, esm_ext
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"\n[extract_multimodal] Total extraction time: {time.perf_counter() - t_start:.1f}s")

    # Compute & save zero-shot complementarity diagnostic table across all datasets
    rows = []
    for d in args.datasets:
        cache_path = cache_dir / f"{d}_multimodal.npz"
        if not cache_path.exists():
            continue
        ls = load_cached_landscape(d, args.data_dir)
        y = ls.y_true
        z_esm = ls.priors["esm2"]
        z_mpnn = ls.priors["mpnn"]
        z_mpnn_full = z_mpnn + ls.priors["mpnn_epi"]
        z_geo = ls.priors["geo"]
        z_blend = _rank_zscore(z_esm) + _rank_zscore(z_mpnn_full)

        def _rho(s: np.ndarray) -> float:
            val = spearmanr(y, s).statistic
            return float(val) if np.isfinite(val) else 0.0

        rows.append({
            "dataset": d,
            "tier": "ProteinGym" if ls.is_full_length_dms else "SSMuLA",
            "n_variants": ls.n_variants,
            "n_sites": ls.n_sites,
            "rho_esm2": _rho(z_esm),
            "rho_mpnn": _rho(z_mpnn),
            "rho_mpnn_full": _rho(z_mpnn_full),
            "rho_geo": _rho(z_geo),
            "rho_equal_blend": _rho(z_blend),
            "top32_esm2": _top_k_mean(y, z_esm, 32),
            "top32_mpnn": _top_k_mean(y, z_mpnn_full, 32),
            "top32_geo": _top_k_mean(y, z_geo, 32),
            "top32_blend": _top_k_mean(y, z_blend, 32),
            "ndcg100_esm2": _ndcg_at_k(y, z_esm, 100),
            "ndcg100_mpnn": _ndcg_at_k(y, z_mpnn_full, 100),
            "ndcg100_blend": _ndcg_at_k(y, z_blend, 100),
            "corr_esm2_mpnn": float(spearmanr(z_esm, z_mpnn_full).statistic),
        })

    df_diag = pd.DataFrame(rows)
    out_csv = args.results_dir / "modality_zeroshot_summary.csv"
    df_diag.to_csv(out_csv, index=False)
    print(f"\n=== Multimodal Zero-Shot Complementarity Summary ({out_csv}) ===")
    cols = [
        "dataset", "rho_esm2", "rho_mpnn", "rho_mpnn_full", "rho_geo",
        "top32_esm2", "top32_mpnn", "corr_esm2_mpnn",
    ]
    print(df_diag[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
