"""Suite 4: Controlled 9-Stage Ablation Staircase, ARD Expert Trajectories, 3D Epistasis
Attribution Maps, and Offline Ultra-Low-N Surrogate Calibration Audit.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from structrank_bo.data.cache_loader import load_cached_landscape
from structrank_bo.benchmark.metrics import ndcg_at_k
from structrank_bo.benchmark.parallel import execute_parallel_campaigns
from structrank_bo.benchmark.runner import MethodSpec
from structrank_bo.models.kernels import build_feature_bundle
from structrank_bo.models.rank_gp import RankGPConfig, StructRankGP

ABLATION_DATASETS = ["GB1", "TrpB4", "TEV", "avGFP"]
ARD_DIAG_DATASETS = ["GB1", "TrpB4", "avGFP", "Pab1", "T7"]


def get_ablation_specs() -> Dict[str, MethodSpec]:
    return {
        "1. StdGP (Seq)": MethodSpec(
            name="1. StdGP (Seq)", family="stdgp", prior_keys=(), embedding_keys=(),
        ),
        "2. + RankGP (Uniform Pairs)": MethodSpec(
            name="2. + RankGP (Uniform Pairs)", family="structrank",
            prior_keys=(), embedding_keys=(), use_contact_kernel=False,
            top_heavy_alpha=0.0, acquisition="ucb",
        ),
        "3. + Top-Heavy ESS RankGP": MethodSpec(
            name="3. + Top-Heavy ESS RankGP", family="structrank",
            prior_keys=(), embedding_keys=(), use_contact_kernel=False,
            top_heavy_alpha=1.0, acquisition="ucb",
        ),
        "4. + 3D Contact-Graph Kernel": MethodSpec(
            name="4. + 3D Contact-Graph Kernel", family="structrank",
            prior_keys=(), embedding_keys=(), use_contact_kernel=True,
            use_3d_contacts=True, top_heavy_alpha=1.0, acquisition="ucb",
        ),
        "5. + H-IDPP + Geo Prior (Zero-GPU)": MethodSpec(
            name="5. + H-IDPP + Geo Prior (Zero-GPU)", family="structrank",
            prior_keys=("geo",), embedding_keys=(), use_contact_kernel=True,
            use_3d_contacts=True, acquisition="hidpp",
        ),
        "6. + ESM-2 Only (No 3D MPNN)": MethodSpec(
            name="6. + ESM-2 Only (No 3D MPNN)", family="structrank",
            prior_keys=("esm2",), embedding_keys=("esm2",), use_contact_kernel=True,
            use_3d_contacts=True, acquisition="hidpp",
        ),
        "7. + ProteinMPNN Only (No ESM-2)": MethodSpec(
            name="7. + ProteinMPNN Only (No ESM-2)", family="structrank",
            prior_keys=("mpnn_full", "geo"), embedding_keys=("mpnn",),
            use_contact_kernel=True, use_3d_contacts=True, acquisition="hidpp",
        ),
        "8. + Multimodal Equal-Prior (No ARD)": MethodSpec(
            name="8. + Multimodal Equal-Prior (No ARD)", family="structrank",
            prior_keys=("esm2", "mpnn_full", "geo"), embedding_keys=("esm2", "mpnn"),
            use_contact_kernel=True, use_3d_contacts=True, use_ard_priors=False,
            acquisition="hidpp",
        ),
        "9. StructRank-BO Full (Multimodal+ARD)": MethodSpec(
            name="9. StructRank-BO Full (Multimodal+ARD)", family="structrank",
            prior_keys=("esm2", "mpnn_full", "geo"), embedding_keys=("esm2", "mpnn"),
            use_contact_kernel=True, use_3d_contacts=True, use_ard_priors=True,
            acquisition="hidpp",
        ),
    }


def run_offline_ultralow_n_audit(data_dir: str, out_dir: Path) -> None:
    """Evaluate offline low-N ranking accuracy (Spearman rho & NDCG@50) at N in {16, 32, 64}."""
    print("\n[Suite 4b] Running offline ultra-low-N surrogate audit (N in {16, 32, 64}) ...", flush=True)
    rows: List[Dict[str, object]] = []
    for ds in ["GB1", "TrpB4", "avGFP", "Pab1"]:
        ls = load_cached_landscape(ds, data_dir=data_dir)
        b_full = build_feature_bundle(ls)
        b_geo = build_feature_bundle(ls, prior_keys=("geo",), embedding_keys=())
        N_pool = ls.n_variants
        for n_tr in (16, 32, 64):
            for seed in range(5):
                rng = np.random.default_rng(seed * 991 + n_tr)
                tr_idx = rng.choice(N_pool, size=n_tr, replace=False)
                mask = np.ones(N_pool, dtype=bool)
                mask[tr_idx] = False
                te_all = np.where(mask)[0]
                # Evaluate on deterministic 5,000-variant test subset for speed & exactness
                te_idx = rng.choice(te_all, size=min(5000, len(te_all)), replace=False)
                y_tr = ls.y_true[tr_idx]
                y_te = ls.y_true[te_idx]

                for tag, bundle, cfg in [
                    ("StructRank-BO (Multimodal)", b_full, RankGPConfig()),
                    ("StructRank-BO (Geo+Seq)", b_geo, RankGPConfig()),
                    ("RankGP (No 3D Contacts)", build_feature_bundle(ls, use_3d_contacts=False), RankGPConfig(use_contact_kernel=False)),
                ]:
                    gp = StructRankGP(cfg).fit(bundle.slice_indices(tr_idx), y_tr)
                    mu, sd = gp.predict(bundle.slice_indices(te_idx))
                    rho = float(spearmanr(y_te, mu).statistic)
                    rows.append({
                        "dataset": ds, "n_train": n_tr, "seed": seed, "model": tag,
                        "spearman_rho": rho if np.isfinite(rho) else 0.0,
                        "ndcg_50": ndcg_at_k(y_te, mu, k=50),
                        "top10_mean": float(np.mean(y_te[np.argsort(-mu)[:10]])),
                    })
    df_off = pd.DataFrame(rows)
    df_off.to_csv(out_dir / "offline_surrogate_raw.csv", index=False)
    df_off.groupby(["n_train", "model"], as_index=False)[["spearman_rho", "ndcg_50", "top10_mean"]].mean().to_csv(
        out_dir / "offline_surrogate_summary.csv", index=False
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Suite 4: Ablations, ARD Trajectories & 3D Attribution")
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--out_dir", type=Path, default=Path("results/ablations"))
    parser.add_argument("--n_seeds", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    specs = get_ablation_specs()

    # 1. 9-stage ablation staircase
    tasks = []
    for ds in ABLATION_DATASETS:
        for seed in range(args.n_seeds):
            for name, spec in specs.items():
                tasks.append((args.data_dir, ds, spec, seed, 8, 8, 8, "clean", False))

    print(f"[Suite 4a: 9-Stage Ablations] {len(tasks)} campaigns ...", flush=True)
    df_raw, _, _ = execute_parallel_campaigns(tasks, max_workers=args.workers, label="Suite4-Ablation")
    df_raw.to_csv(args.out_dir / "ablation_raw.csv", index=False)

    metric_cols = ["final_max", "final_top10", "auc_max", "hit_80", "hit_90", "top10_diversity"]
    df_sum = df_raw.groupby("method", as_index=False)[metric_cols].mean()
    # Preserve numerical stage order 1..9
    stage_order = list(specs.keys())
    df_sum["order"] = df_sum["method"].apply(lambda s: stage_order.index(s))
    df_sum = df_sum.sort_values("order").drop(columns=["order"])
    df_sum.to_csv(args.out_dir / "ablation_summary.csv", index=False)
    print("\n=== 9-Stage Controlled Ablation Staircase ===")
    print(df_sum.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # 2. Record round-by-round ARD expert weight trajectories & 3D contact edge attributions
    print("\n[Suite 4c] Recording ARD modality trajectories & 3D epistatic edge attributions ...", flush=True)
    diag_spec = MethodSpec(
        name="StructRank-BO (Diag)",
        family="structrank",
        prior_keys=("esm2", "mpnn", "mpnn_epi", "geo"),
        embedding_keys=("esm2", "mpnn"),
        use_3d_contacts=True,
        use_contact_kernel=True,
        use_ard_priors=True,
        learn_edge_multipliers=True,
        acquisition="hidpp",
    )
    diag_tasks = [
        (args.data_dir, ds, diag_spec, seed, 8, 8, 8, "clean", True)
        for ds in ARD_DIAG_DATASETS
        for seed in range(5)
    ]
    _, _, diag_records = execute_parallel_campaigns(diag_tasks, max_workers=args.workers, label="Suite4-ARD")

    ard_rows = []
    edge_rows = []
    for rec in diag_records:
        base = {k: v for k, v in rec.items() if k != "contact_weights_norm"}
        ard_rows.append(base)
        if "contact_weights_norm" in rec and rec["dataset"] in ("GB1", "TrpB4", "T7"):
            A = rec["contact_weights_norm"]
            L = A.shape[0]
            if L <= 6 and rec["round"] == 8:
                for p in range(L):
                    for q in range(p + 1, L):
                        edge_rows.append({
                            "dataset": rec["dataset"],
                            "seed": rec["seed"],
                            "site_p": p,
                            "site_q": q,
                            "edge_weight": float(A[p, q]),
                        })
    pd.DataFrame(ard_rows).to_csv(args.out_dir / "ard_trajectories.csv", index=False)
    if edge_rows:
        pd.DataFrame(edge_rows).to_csv(args.out_dir / "contact_edge_attributions.csv", index=False)

    # 3. Offline ultra-low-N calibration audit
    run_offline_ultralow_n_audit(args.data_dir, args.out_dir)


if __name__ == "__main__":
    main()
