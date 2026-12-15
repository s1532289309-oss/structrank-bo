"""Unified loader for raw and cached multimodal (3D structure + ESM-2 + ProteinMPNN) landscapes."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .dms_loader import PROTEINGYM_BENCHMARKS, get_wt_context, load_proteingym_landscape
from .landscapes import ProteinLandscape, load_landscape_csv


def load_raw_landscape(dataset: str, data_dir: str | Path = "data") -> ProteinLandscape:
    """Load raw SSMuLA or ProteinGym landscape without multimodal cache."""
    root = Path(data_dir)
    fa_dir = root / "fastas"
    ls_dir = root / "landscapes"
    pg_dir = root / "proteingym"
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
    """Load a ProteinLandscape populated with cached 3D structure + ESM-2 + ProteinMPNN features."""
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
