"""Wet-lab CLI utility: recommend the next ultra-low-N batch of protein mutants given
a cached landscape (or custom CSV + PDB) and observed multi-round assay table.

Example usage:
    python scripts/recommend_next_round.py --dataset GB1 --observed_csv my_rounds.csv --batch_size 8
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from structrank_bo.data.cache_loader import load_cached_landscape
from structrank_bo.acquisition.hidpp import select_hidpp_batch
from structrank_bo.models.kernels import build_feature_bundle
from structrank_bo.models.rank_gp import RankGPConfig, StructRankGP


def main() -> None:
    parser = argparse.ArgumentParser(description="Recommend next-round mutants using StructRank-BO.")
    parser.add_argument("--dataset", type=str, default="GB1", help="Cached benchmark dataset name")
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--observed_csv", type=Path, required=True,
                        help="CSV with columns: seq (or mutant), fitness, and optional round")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--current_round", type=int, default=1)
    parser.add_argument("--total_rounds", type=int, default=8)
    parser.add_argument("--zero_gpu_mode", action="store_true", help="Use Geo+Seq mode without ESM-2/MPNN")
    parser.add_argument("--within_round_only", action="store_true",
                        help="Enable exact invariance to arbitrary per-round monotonic drift")
    parser.add_argument("--out_csv", type=Path, default=Path("recommended_next_batch.csv"))
    args = parser.parse_args()

    ls = load_cached_landscape(args.dataset, data_dir=args.data_dir)
    seq_to_idx = {s: i for i, s in enumerate(ls.seqs)}

    obs_df = pd.read_csv(args.observed_csv)
    seq_col = "seq" if "seq" in obs_df.columns else ("mutant" if "mutant" in obs_df.columns else obs_df.columns[0])
    fit_col = "fitness" if "fitness" in obs_df.columns else obs_df.columns[1]

    train_idx = []
    y_obs = []
    rounds_obs = []
    for idx_r, row in obs_df.iterrows():
        s = str(row[seq_col]).strip()
        if s in seq_to_idx:
            train_idx.append(seq_to_idx[s])
            y_obs.append(float(row[fit_col]))
            rounds_obs.append(int(row["round"]) if "round" in obs_df.columns else 0)

    if len(train_idx) < 2:
        raise ValueError(f"Matched only {len(train_idx)} observed sequences in {args.dataset}.")

    train_idx_arr = np.asarray(train_idx, dtype=np.int64)
    y_arr = np.asarray(y_obs, dtype=np.float64)
    r_arr = np.asarray(rounds_obs, dtype=np.int64)

    if args.zero_gpu_mode:
        bundle = build_feature_bundle(ls, prior_keys=("geo",), embedding_keys=())
    else:
        bundle = build_feature_bundle(ls, prior_keys=("esm2", "mpnn_full", "geo"), embedding_keys=("esm2", "mpnn"))

    cfg = RankGPConfig(within_round_only=args.within_round_only)
    gp = StructRankGP(cfg).fit(bundle.slice_indices(train_idx_arr), y_arr, r_arr)

    seen = np.zeros(ls.n_variants, dtype=bool)
    seen[train_idx_arr] = True
    unseen_idx = np.where(~seen)[0].astype(np.int64)

    mu_u, sd_u = gp.predict(bundle.slice_indices(unseen_idx))
    mean_all = np.full(ls.n_variants, -1e9, dtype=np.float64)
    std_all = np.zeros(ls.n_variants, dtype=np.float64)
    mean_all[unseen_idx] = mu_u
    std_all[unseen_idx] = sd_u

    def _cov_fn(sub_idx: np.ndarray) -> np.ndarray:
        _, cov = gp.predict(bundle.slice_indices(sub_idx), return_full_cov=True)
        return cov

    picks = select_hidpp_batch(
        mean_all=mean_all,
        std_all=std_all,
        unseen_idx=unseen_idx,
        cov_fn=_cov_fn,
        batch_size=args.batch_size,
        round_idx=max(0, args.current_round - 1),
        n_rounds=args.total_rounds,
    )

    out_rows = []
    for slot, idx in enumerate(picks):
        out_rows.append({
            "slot": slot,
            "role": "exploitation_anchor" if slot == 0 else "hidpp_diverse",
            "variant": ls.seqs[int(idx)],
            "latent_mean": float(mean_all[int(idx)]),
            "latent_std": float(std_all[int(idx)]),
            "z_esm2": float(ls.priors["esm2"][int(idx)]),
            "z_mpnn_full": float(ls.priors["mpnn_full"][int(idx)]),
            "z_geo": float(ls.priors["geo"][int(idx)]),
        })
    df_out = pd.DataFrame(out_rows)
    df_out.to_csv(args.out_csv, index=False)

    diag = gp.get_diagnostics()
    print(f"[StructRank-BO] Fitted on N={len(train_idx)} variants (Newton iters={diag['newton_iters']})")
    print("  Learned ARD modality gates:", {k: round(v, 3) for k, v in diag.items() if k.startswith(("tau_", "mu0_"))})
    print(f"  Saved {len(df_out)} recommended variants to {args.out_csv}:")
    print(df_out.to_string(index=False))


if __name__ == "__main__":
    main()
