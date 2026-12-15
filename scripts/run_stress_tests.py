"""Suite 3: Realistic Ultra-Low-N Multi-Round Wet-Lab Assay Stress Tests.

Evaluates 4 realistic wet-lab corruption regimes across GB1, TrpB4, avGFP, TrpB3D:
  1. `nonlinear_round_drift`: Distinct monotonic power/scale/offset calibration drift every round.
  2. `lod_005_ceil_035`: Simultaneous LOD=0.05 censoring + 0.35 saturation ceiling + floor noise.
  3. `heavy_tail_outliers`: 10% heavy-tailed plate-swap outliers + 15% heteroscedastic noise.
  4. `wetlab_combined`: All pathologies simultaneously.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from structrank_bo.benchmark.metrics import paired_wilcoxon_table
from structrank_bo.benchmark.parallel import execute_parallel_campaigns
from structrank_bo.benchmark.runner import MethodSpec, get_standard_methods

STRESS_DATASETS = ["GB1", "TrpB4", "avGFP", "TrpB3D"]
STRESS_REGIMES = ["nonlinear_round_drift", "lod_005_ceil_035", "heavy_tail_outliers", "wetlab_combined"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Suite 3: Ultra-Low-N Multi-Round Wet-Lab Stress Tests")
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--out_dir", type=Path, default=Path("results/stress_tests"))
    parser.add_argument("--n_seeds", type=int, default=8)
    parser.add_argument("--n_init", type=int, default=8)
    parser.add_argument("--n_rounds", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_methods = get_standard_methods()
    stress_methods = {
        "StructRank-BO (Multimodal)": all_methods["StructRank-BO (Multimodal)"],
        "StructRank-BO (Within-Round)": MethodSpec(
            name="StructRank-BO (Within-Round)",
            family="structrank",
            prior_keys=("esm2", "mpnn_full", "geo"),
            embedding_keys=("esm2", "mpnn"),
            use_3d_contacts=True,
            use_contact_kernel=True,
            use_ard_priors=True,
            within_round_only=True,
            acquisition="hidpp",
        ),
        "StructRank-BO (Geo+Seq)": all_methods["StructRank-BO (Geo+Seq)"],
        "TobitGE-BO (Multimodal)": all_methods["TobitGE-BO (Multimodal)"],
        "TobitGE-BO (ESM-2)": all_methods["TobitGE-BO (ESM-2)"],
        "StdGP-UCB (Multimodal)": all_methods["StdGP-UCB (Multimodal)"],
        "StdGP-UCB (Seq)": all_methods["StdGP-UCB (Seq)"],
        "LogGP-UCB": all_methods["LogGP-UCB"],
        "RankMLP-UCB (Multimodal)": all_methods["RankMLP-UCB (Multimodal)"],
        "AdaLead": all_methods["AdaLead"],
    }

    tasks = []
    for ds in STRESS_DATASETS:
        for reg in STRESS_REGIMES:
            for seed in range(args.n_seeds):
                for m_name, spec in stress_methods.items():
                    tasks.append((
                        args.data_dir, ds, spec, seed,
                        args.n_init, args.n_rounds, args.batch_size, reg, False,
                    ))

    print(
        f"[Suite 3: Stress Tests] {len(STRESS_DATASETS)} datasets x {len(STRESS_REGIMES)} regimes x "
        f"{args.n_seeds} seeds x {len(stress_methods)} methods = {len(tasks)} campaigns",
        flush=True,
    )
    df_raw, _, _ = execute_parallel_campaigns(tasks, max_workers=args.workers, label="Suite3-Stress")
    df_raw.to_csv(args.out_dir / "stress_raw.csv", index=False)

    metric_cols = ["final_max", "final_top10", "auc_max", "auc_top10", "hit_80", "top10_diversity"]
    df_by_reg = df_raw.groupby(["regime", "method"], as_index=False)[metric_cols].mean()
    df_by_reg.to_csv(args.out_dir / "stress_by_regime.csv", index=False)

    df_summary = df_raw.groupby("method", as_index=False)[metric_cols].mean()
    w_top10 = paired_wilcoxon_table(
        df_raw, "StructRank-BO (Multimodal)", metric="final_top10", group_cols=("dataset", "regime", "seed")
    )
    df_summary = df_summary.merge(
        w_top10[["method", "wilcoxon_p"]].rename(columns={"wilcoxon_p": "p_vs_ref_top10"}), on="method", how="left"
    ).sort_values("final_top10", ascending=False)
    df_summary.to_csv(args.out_dir / "stress_summary.csv", index=False)

    print("\n=== Suite 3 Overall Stress Summary ===")
    print(df_summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
