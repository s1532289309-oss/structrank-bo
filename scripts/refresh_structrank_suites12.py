"""Refresh StructRank-BO methods in Suite 1 & Suite 2 on identical paired seeds without re-running
unchanged external baselines, and recompute exact aggregate summaries & paired Wilcoxon tests.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from structrank_bo.benchmark.metrics import paired_wilcoxon_table
from structrank_bo.benchmark.parallel import execute_parallel_campaigns
from structrank_bo.benchmark.runner import get_standard_methods

METRIC_COLS = [
    "final_max", "final_top5", "final_top10", "auc_max", "auc_top10",
    "hit_80", "hit_90", "n_top1pct_hits", "top10_diversity", "mean_batch_diversity", "wall_seconds",
]


def _refresh_suite(
    out_dir: Path,
    datasets: list[str],
    raw_name: str,
    traj_name: str,
    by_ds_name: str,
    overall_name: str,
    n_seeds: int = 10,
    workers: int = 8,
    label: str = "Refresh",
) -> None:
    methods = get_standard_methods()
    ours = ["StructRank-BO (Multimodal)", "StructRank-BO (Geo+Seq)"]

    tasks = [
        ("data", ds, methods[m], seed, 8, 8, 8, "clean", False)
        for ds in datasets
        for seed in range(n_seeds)
        for m in ours
    ]
    print(f"[{label}] Refreshing {len(tasks)} StructRank-BO campaigns ...", flush=True)
    df_new_raw, df_new_traj, _ = execute_parallel_campaigns(tasks, max_workers=workers, label=label)

    df_old_raw = pd.read_csv(out_dir / raw_name)
    df_old_traj = pd.read_csv(out_dir / traj_name)

    df_raw = pd.concat([df_old_raw[~df_old_raw["method"].isin(ours)], df_new_raw], ignore_index=True)
    df_traj = pd.concat([df_old_traj[~df_old_traj["method"].isin(ours)], df_new_traj], ignore_index=True)

    df_raw.to_csv(out_dir / raw_name, index=False)
    df_traj.to_csv(out_dir / traj_name, index=False)

    df_by_ds = df_raw.groupby(["dataset", "method"], as_index=False)[METRIC_COLS].mean()
    df_by_ds.to_csv(out_dir / by_ds_name, index=False)

    df_overall = df_raw.groupby("method", as_index=False)[METRIC_COLS].mean()
    w_t10 = paired_wilcoxon_table(df_raw, "StructRank-BO (Multimodal)", metric="final_top10")
    w_max = paired_wilcoxon_table(df_raw, "StructRank-BO (Multimodal)", metric="final_max")
    df_overall = df_overall.merge(
        w_t10[["method", "wilcoxon_p"]].rename(columns={"wilcoxon_p": "p_vs_ref_top10"}), on="method", how="left"
    ).merge(
        w_max[["method", "wilcoxon_p"]].rename(columns={"wilcoxon_p": "p_vs_ref_max"}), on="method", how="left"
    ).sort_values("final_top10", ascending=False)
    df_overall.to_csv(out_dir / overall_name, index=False)

    print(f"\n=== {label} Updated Overall Summary ===")
    cols = ["method", "final_max", "final_top10", "auc_max", "hit_80", "hit_90", "p_vs_ref_top10"]
    print(df_overall[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))


def main() -> None:
    _refresh_suite(
        out_dir=Path("results/main_benchmark"),
        datasets=["GB1", "TrpB4", "TEV", "T7", "TrpB3A", "TrpB3C"],
        raw_name="raw_runs.csv",
        traj_name="trajectories.csv",
        by_ds_name="summary_by_landscape.csv",
        overall_name="summary_overall.csv",
        n_seeds=10,
        workers=8,
        label="Suite1-Refresh",
    )
    _refresh_suite(
        out_dir=Path("results/proteingym_dms"),
        datasets=["avGFP", "AAV2", "Pab1"],
        raw_name="dms_raw_runs.csv",
        traj_name="dms_trajectories.csv",
        by_ds_name="dms_summary_by_dataset.csv",
        overall_name="dms_summary_overall.csv",
        n_seeds=10,
        workers=8,
        label="Suite2-Refresh",
    )


if __name__ == "__main__":
    main()
