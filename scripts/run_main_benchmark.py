"""Suite 1: Main Ultra-Low-N Combinatorial Multi-Landscape Benchmark (SSMuLA, 6 datasets).

Protocol: N_0 = 8 initial variants + 8 active rounds x 8 variants = 72 total evaluations
(strictly <= 10 rounds, <= 100 samples), paired across 10 random seeds x 16 methods = 960 campaigns.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from structrank_bo.benchmark.metrics import paired_wilcoxon_table
from structrank_bo.benchmark.parallel import execute_parallel_campaigns
from structrank_bo.benchmark.runner import get_standard_methods

MAIN_DATASETS = ["GB1", "TrpB4", "TEV", "T7", "TrpB3A", "TrpB3C"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Suite 1: Main Ultra-Low-N Combinatorial Benchmark")
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--out_dir", type=Path, default=Path("results/main_benchmark"))
    parser.add_argument("--datasets", nargs="+", default=MAIN_DATASETS)
    parser.add_argument("--n_seeds", type=int, default=10)
    parser.add_argument("--n_init", type=int, default=8)
    parser.add_argument("--n_rounds", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    methods = get_standard_methods()

    # Order tasks grouped by dataset so workers hit local landscape cache efficiently
    tasks = []
    for ds in args.datasets:
        for seed in range(args.n_seeds):
            for m_name, spec in methods.items():
                tasks.append((
                    args.data_dir, ds, spec, seed,
                    args.n_init, args.n_rounds, args.batch_size, "clean", False,
                ))

    print(
        f"[Suite 1: Main Combinatorial] {len(args.datasets)} landscapes x {args.n_seeds} seeds x "
        f"{len(methods)} methods = {len(tasks)} campaigns "
        f"(N0={args.n_init} + {args.n_rounds}x{args.batch_size} = {args.n_init + args.n_rounds*args.batch_size})",
        flush=True,
    )
    df_raw, df_traj, _ = execute_parallel_campaigns(tasks, max_workers=args.workers, label="Suite1-SSMuLA")

    df_raw.to_csv(args.out_dir / "raw_runs.csv", index=False)
    df_traj.to_csv(args.out_dir / "trajectories.csv", index=False)

    # Aggregate summaries
    metric_cols = [
        "final_max", "final_top5", "final_top10", "auc_max", "auc_top10",
        "hit_80", "hit_90", "n_top1pct_hits", "top10_diversity", "mean_batch_diversity", "wall_seconds",
    ]
    df_by_ds = df_raw.groupby(["dataset", "method"], as_index=False)[metric_cols].mean()
    df_by_ds.to_csv(args.out_dir / "summary_by_landscape.csv", index=False)

    df_overall = df_raw.groupby("method", as_index=False)[metric_cols].mean()
    w_top10 = paired_wilcoxon_table(df_raw, "StructRank-BO (Multimodal)", metric="final_top10")
    w_max = paired_wilcoxon_table(df_raw, "StructRank-BO (Multimodal)", metric="final_max")
    df_overall = df_overall.merge(
        w_top10[["method", "wilcoxon_p"]].rename(columns={"wilcoxon_p": "p_vs_ref_top10"}), on="method", how="left"
    ).merge(
        w_max[["method", "wilcoxon_p"]].rename(columns={"wilcoxon_p": "p_vs_ref_max"}), on="method", how="left"
    ).sort_values("final_top10", ascending=False)
    df_overall.to_csv(args.out_dir / "summary_overall.csv", index=False)

    print("\n=== Suite 1 Overall Summary (Sorted by Top-10) ===")
    cols = ["method", "final_max", "final_top10", "auc_max", "hit_80", "hit_90", "top10_diversity", "p_vs_ref_top10"]
    print(df_overall[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
