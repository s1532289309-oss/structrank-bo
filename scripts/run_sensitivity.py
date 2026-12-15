"""Suite 5: Ultra-Low-N Budget & Round-Schedule Sensitivity (N <= 96, <= 10 rounds),
Empirical Monotonic Invariance Verification, and Newton Complexity Profiling.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from structrank_bo.data.cache_loader import load_cached_landscape
from structrank_bo.benchmark.parallel import execute_parallel_campaigns
from structrank_bo.benchmark.runner import get_standard_methods
from structrank_bo.models.kernels import build_feature_bundle
from structrank_bo.models.rank_gp import RankGPConfig, StructRankGP

BUDGET_SCHEDULES = [
    ("N44 (8+6x6)", 8, 6, 6),
    ("N56 (8+6x8)", 8, 6, 8),
    ("N72 (8+8x8)", 8, 8, 8),
    ("N82 (10+9x8)", 10, 9, 8),
    ("N96 (12+7x12)", 12, 7, 12),
]

SENS_DATASETS = ["GB1", "TrpB4", "avGFP", "Pab1"]


def run_newton_and_invariance_profile(data_dir: str, out_dir: Path) -> None:
    """Profile damped Newton iteration counts, wall-clock runtime, and numeric invariance."""
    ls = load_cached_landscape("GB1", data_dir=data_dir)
    bundle = build_feature_bundle(ls)
    rng = np.random.default_rng(0)

    # Warm up PyTorch/BLAS once so N=8 timing reflects true steady-state cost
    _w_idx = rng.choice(ls.n_variants, size=8, replace=False)
    StructRankGP(RankGPConfig()).fit(bundle.slice_indices(_w_idx), ls.y_true[_w_idx])

    prof_rows = []
    for n_tr in (8, 16, 24, 32, 48, 64, 80, 96):
        for rep in range(3):
            idx = rng.choice(ls.n_variants, size=n_tr, replace=False)
            y_tr = ls.y_true[idx]
            r_tr = np.arange(n_tr) // 8
            tr_b = bundle.slice_indices(idx)

            t0 = time.perf_counter()
            gp = StructRankGP(RankGPConfig()).fit(tr_b, y_tr, r_tr)
            t_fit = time.perf_counter() - t0

            t1 = time.perf_counter()
            mu, sd = gp.predict(bundle)
            t_pred = time.perf_counter() - t1

            prof_rows.append({
                "n_train": n_tr,
                "rep": rep,
                "newton_iters": gp._last_newton_iters,
                "fit_seconds": t_fit,
                "predict_149k_seconds": t_pred,
                "total_seconds": t_fit + t_pred,
            })

    df_prof = pd.DataFrame(prof_rows)
    df_prof.to_csv(out_dir / "complexity_newton_profile.csv", index=False)

    # Numeric monotonic invariance audit (Theorem 2a): strictly positive non-tied targets
    idx = rng.choice(ls.n_variants, size=32, replace=False)
    cand_idx = rng.choice(ls.n_variants, size=500, replace=False)
    y_base = ls.y_true[idx]
    y_pos = 0.05 + y_base + 1e-3 * np.arange(1, len(y_base) + 1) / len(y_base)
    tr_b = bundle.slice_indices(idx)
    te_b = bundle.slice_indices(cand_idx)

    cfg = RankGPConfig(adaptive_dead_floor=False, tie_rel_tol=0.0, n_opt_steps=25)
    gp0 = StructRankGP(cfg).fit(tr_b, y_pos)
    mu0, sd0 = gp0.predict(te_b)

    inv_rows = []
    for w_name, y_w in [
        ("Identity (y)", y_pos),
        ("Cubic (y^3)", y_pos ** 3.0),
        ("Exponential (exp(4y)-1)", np.exp(4.0 * y_pos) - 1.0),
        ("Logarithmic (log(1+50y))", np.log1p(50.0 * y_pos)),
        ("Sigmoid (1/(1+exp(-8(y-0.3))))", 1.0 / (1.0 + np.exp(-8.0 * (y_pos - 0.3)))),
    ]:
        gpw = StructRankGP(cfg).fit(tr_b, y_w)
        muw, sdw = gpw.predict(te_b)
        inv_rows.append({
            "transform": w_name,
            "max_abs_mu_diff": float(np.max(np.abs(mu0 - muw))),
            "max_abs_sd_diff": float(np.max(np.abs(sd0 - sdw))),
            "lml_diff": float(abs(gp0._last_lml - gpw._last_lml)),
        })
    pd.DataFrame(inv_rows).to_csv(out_dir / "monotonic_invariance_audit.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Suite 5: Ultra-Low-N Budget Sweep & Profiling")
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--out_dir", type=Path, default=Path("results/sensitivity"))
    parser.add_argument("--n_seeds", type=int, default=6)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_methods = get_standard_methods()
    sens_methods = [
        all_methods["StructRank-BO (Multimodal)"],
        all_methods["StructRank-BO (Geo+Seq)"],
        all_methods["TobitGE-BO (Multimodal)"],
        all_methods["TobitGE-BO (ESM-2)"],
        all_methods["StdGP-UCB (Multimodal)"],
    ]

    all_dfs = []
    for sched_label, n_init, n_rounds, b_size in BUDGET_SCHEDULES:
        tasks = [
            (args.data_dir, ds, spec, seed, n_init, n_rounds, b_size, "clean", False)
            for ds in SENS_DATASETS
            for seed in range(args.n_seeds)
            for spec in sens_methods
        ]
        print(f"[Suite 5: {sched_label}] {len(tasks)} campaigns ...", flush=True)
        df_s, _, _ = execute_parallel_campaigns(tasks, max_workers=args.workers, label=sched_label)
        df_s["schedule"] = sched_label
        df_s["total_budget"] = n_init + n_rounds * b_size
        df_s["n_rounds_total"] = n_rounds + 1
        df_s["batch_size"] = b_size
        all_dfs.append(df_s)

    df_all = pd.concat(all_dfs, ignore_index=True)
    df_all.to_csv(args.out_dir / "budget_sweep_raw.csv", index=False)
    df_sum = df_all.groupby(["schedule", "total_budget", "method"], as_index=False)[
        ["final_max", "final_top10", "auc_max", "hit_80"]
    ].mean()
    df_sum.to_csv(args.out_dir / "budget_sweep_summary.csv", index=False)

    print("\n[Suite 5b] Profiling Newton convergence, runtime & exact invariance ...", flush=True)
    run_newton_and_invariance_profile(args.data_dir, args.out_dir)

    print("\n=== Suite 5 Budget Sweep Summary ===")
    print(df_sum.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
