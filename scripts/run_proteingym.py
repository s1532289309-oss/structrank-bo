"""Suite 2: Full-Length Multi-Mutant ProteinGym DMS Ultra-Low-N Benchmark (`avGFP`, `AAV2`, `Pab1`).

Protocol: N_0 = 8 + 8 rounds x 8 = 72 total evaluations across 10 paired seeds x 16 methods = 480 campaigns.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from structrank_bo.benchmark.metrics import paired_wilcoxon_table
from structrank_bo.benchmark.parallel import execute_parallel_campaigns
from structrank_bo.benchmark.runner import get_standard_methods

DMS_DATASETS = ["avGFP", "AAV2", "Pab1"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Suite 2: ProteinGym Full-Length DMS Ultra-Low-N Benchmark")
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--out_dir", type=Path, default=Path("results/proteingym_dms"))
    parser.add_argument("--datasets", nargs="+", default=DMS_DATASETS)
    parser.add_argument("--n_seeds", type=int, default=10)
    parser.add_argument("--n_init", type=int, default=8)
    parser.add_argument("--n_rounds", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    methods = get_standard_methods()

    tasks = []
    for ds in args.datasets:
        for seed in range(args.n_seeds):
            for m_name, spec in methods.items():
                tasks.append((
                    args.data_dir, ds, spec, seed,
                    args.n_init, args.n_rounds, args.batch_size, "clean", False,
                ))

    print(
        f"[Suite 2: ProteinGym DMS] {len(args.datasets)} proteins x {args.n_seeds} seeds x "
        f"{len(methods)} methods = {len(tasks)} campaigns (N={args.n_init + args.n_rounds*args.batch_size})",
        flush=True,
    )
    df_raw, df_traj, _ = execute_parallel_campaigns(tasks, max_workers=args.workers, label="Suite2-DMS")

    df_raw.to_csv(args.out_dir / "dms_raw_runs.csv", index=False)
    df_traj.to_csv(args.out_dir / "dms_trajectories.csv", index=False)

    metric_cols = [
        "final_max", "final_top5", "final_top10", "auc_max", "auc_top10",
        "hit_80", "hit_90", "n_top1pct_hits", "top10_diversity", "mean_batch_diversity", "wall_seconds",
    ]
    df_by_ds = df_raw.groupby(["dataset", "method"], as_index=False)[metric_cols].mean()
    df_by_ds.to_csv(args.out_dir / "dms_summary_by_dataset.csv", index=False)

    df_overall = df_raw.groupby("method", as_index=False)[metric_cols].mean()
    w_top10 = paired_wilcoxon_table(df_raw, "StructRank-BO (Multimodal)", metric="final_top10")
    w_max = paired_wilcoxon_table(df_raw, "StructRank-BO (Multimodal)", metric="final_max")
    df_overall = df_overall.merge(
        w_top10[["method", "wilcoxon_p"]].rename(columns={"wilcoxon_p": "p_vs_ref_top10"}), on="method", how="left"
    ).merge(
        w_max[["method", "wilcoxon_p"]].rename(columns={"wilcoxon_p": "p_vs_ref_max"}), on="method", how="left"
    ).sort_values("final_top10", ascending=False)
    df_overall.to_csv(args.out_dir / "dms_summary_overall.csv", index=False)

    print("\n=== Suite 2 ProteinGym DMS Overall Summary ===")
    cols = ["method", "final_max", "final_top10", "auc_max", "hit_80", "top10_diversity", "p_vs_ref_top10"]
    print(df_overall[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
