"""Unit tests for 3D PDB structure alignment, virtual C_beta geometry, and cached multimodal priors."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from structrank_bo.data.structures import _virtual_cb, align_sequence_to_chain


def test_semi_global_alignment_exact_and_partial_domain() -> None:
    wt = "MNTINIAKNDFSDIELAAIPFNTLADHYGERLAREQLALEHESYEMGEARFRKMFERQLK"
    # Partial domain with 1 substitution and 1 internal deletion
    pdb_sub = wt[10:45]
    mapping, ident = align_sequence_to_chain(wt, pdb_sub)
    assert ident == 1.0
    assert len(mapping) == len(pdb_sub)
    for k in range(len(pdb_sub)):
        assert mapping[10 + k] == k

    # Mutated domain test
    pdb_mut = wt[5:25] + "A" + wt[26:48]
    mapping2, ident2 = align_sequence_to_chain(wt, pdb_mut)
    assert ident2 > 0.95
    assert 10 in mapping2 and mapping2[10] == 5


def test_virtual_cb_bond_length_geometry() -> None:
    # Idealized peptide backbone N, CA, C coordinates (Angstroms)
    n = np.array([1.458, 0.0, 0.0], dtype=np.float32)
    ca = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    c = np.array([-0.528, 1.426, 0.0], dtype=np.float32)
    cb = _virtual_cb(n, ca, c)
    # Physical CA-CB bond length is ~1.52-1.54 A
    bond_len = float(np.linalg.norm(cb - ca))
    assert 1.45 <= bond_len <= 1.60


def test_cached_multimodal_datasets_integrity() -> None:
    cache_dir = Path("data/cache")
    if not cache_dir.exists():
        pytest.skip("Multimodal cache not generated yet")
    files = sorted(cache_dir.glob("*_multimodal.npz"))
    assert len(files) >= 10
    for f in files:
        npz = np.load(f)
        for key in ("contact_dist_matrix", "site_burial", "z_geo", "z_mpnn", "z_mpnn_epi", "z_esm2", "phi_mpnn", "phi_esm2"):
            arr = npz[key]
            assert np.all(np.isfinite(arr)), f"Non-finite values in {f.name}:{key}"
        D = npz["contact_dist_matrix"]
        assert D.shape[0] == D.shape[1]
        assert np.allclose(D, D.T, atol=1e-5)
        assert np.allclose(np.diag(D), 0.0, atol=1e-6)
        assert np.std(npz["z_esm2"]) > 1e-4
        assert np.std(npz["z_mpnn"]) > 1e-4
