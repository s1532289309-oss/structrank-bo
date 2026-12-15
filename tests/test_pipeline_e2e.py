"""End-to-end ultra-low-N closed-loop pipeline smoke test on real cached protein landscape."""

from __future__ import annotations

from pathlib import Path

import pytest

from structrank_bo.data.cache_loader import load_cached_landscape
from structrank_bo.benchmark.runner import get_standard_methods, run_single_campaign


def test_e2e_real_landscape_smoke_all_core_families() -> None:
    if not Path("data/cache/T7_multimodal.npz").exists():
        pytest.skip("Cached T7 dataset not available")

    ls = load_cached_landscape("T7", data_dir="data")
    methods = get_standard_methods()

    for m_name in [
        "StructRank-BO (Multimodal)",
        "StructRank-BO (Geo+Seq)",
        "TobitGE-BO (Multimodal)",
        "StdGP-UCB (Multimodal)",
        "RankMLP-UCB (Multimodal)",
        "AdaLead",
        "ProteinMPNN-ZeroShot",
    ]:
        res = run_single_campaign(
            ls,
            methods[m_name],
            seed=0,
            n_init=8,
            n_rounds=3,
            batch_size=6,
            regime_name="clean",
            record_diagnostics=(m_name == "StructRank-BO (Multimodal)"),
        )
        summ = res["summary"]
        assert summ["n_total_evals"] == 8 + 3 * 6
        assert 0.0 <= summ["final_max"] <= 1.0 + 1e-9
        assert 0.0 <= summ["final_top10"] <= summ["final_max"] + 1e-9
        assert len(res["trajectory"]) == 4
        if m_name == "StructRank-BO (Multimodal)":
            assert len(res["diagnostics"]) == 3
            assert "tau_esm2" in res["diagnostics"][0]
            assert "tau_mpnn_full" in res["diagnostics"][0]

    # Stress test smoke check under nonlinear_round_drift & wetlab_combined
    for reg in ("nonlinear_round_drift", "wetlab_combined"):
        res = run_single_campaign(
            ls,
            methods["StructRank-BO (Multimodal)"],
            seed=1,
            n_init=8,
            n_rounds=3,
            batch_size=6,
            regime_name=reg,
        )
        assert res["summary"]["n_total_evals"] == 26
        assert 0.0 <= res["summary"]["final_max"] <= 1.0 + 1e-9
