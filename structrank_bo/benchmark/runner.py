"""Unified paired multi-round closed-loop ALDE benchmark runner."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from structrank_bo.acquisition.hidpp import (
    select_bucb_pe_batch,
    select_hidpp_batch,
    select_joint_ts_batch,
    select_topk_batch,
)
from structrank_bo.benchmark.metrics import compute_campaign_metrics
from structrank_bo.data.assay_simulator import ASSAY_REGIMES, AssayRegime, WetLabAssayOracle
from structrank_bo.data.landscapes import ProteinLandscape
from structrank_bo.models.baselines import (
    AdaLeadBaseline,
    BoostEnsembleTSBaseline,
    NeuralEnsembleBaseline,
    StandardGPBaseline,
)
from structrank_bo.models.kernels import PoolFeatureBundle, build_feature_bundle, standardize_prior_vector
from structrank_bo.models.rank_gp import RankGPConfig, StructRankGP
from structrank_bo.models.tobit_reference import TobitGEReferenceSurrogate, TobitReferenceConfig


@dataclass
class MethodSpec:
    """Declarative specification of any proposed method, ablation, or baseline."""

    name: str
    family: str  # 'structrank', 'tobit', 'stdgp', 'loggp', 'rankmlp', 'dnnts', 'boostts', 'adalead', 'zeroshot', 'random'
    prior_keys: Tuple[str, ...] = ("esm2", "mpnn_full", "geo")
    embedding_keys: Tuple[str, ...] = ("esm2", "mpnn")
    use_3d_contacts: bool = True
    use_contact_kernel: bool = True
    use_ard_priors: bool = True
    learn_edge_multipliers: bool = False
    acquisition: str = "hidpp"  # 'hidpp', 'bucb', 'ts', 'ucb'
    top_heavy_alpha: float = 1.25
    ess_multiplier: float = 2.5
    within_round_only: bool = False
    estimate_round_drift: bool = True
    adaptive_dead_floor: bool = True
    beta_init: float = 2.0
    beta_final: float = 0.45
    zeroshot_key: str = "esm2"


def get_standard_methods() -> Dict[str, MethodSpec]:
    """Return the complete registry of 15 main head-to-head methods."""
    return {
        # --- Ours (StructRank-BO) ---
        "StructRank-BO (Multimodal)": MethodSpec(
            name="StructRank-BO (Multimodal)",
            family="structrank",
            prior_keys=("esm2", "mpnn_full", "geo"),
            embedding_keys=("esm2", "mpnn"),
            use_3d_contacts=True,
            use_contact_kernel=True,
            use_ard_priors=True,
            acquisition="hidpp",
        ),
        "StructRank-BO (Geo+Seq)": MethodSpec(
            name="StructRank-BO (Geo+Seq)",
            family="structrank",
            prior_keys=("geo",),
            embedding_keys=(),
            use_3d_contacts=True,
            use_contact_kernel=True,
            use_ard_priors=True,
            acquisition="hidpp",
        ),
        # --- Direct Head-to-Head Reference: TobitGE-BO (Yan, 2026) ---
        "TobitGE-BO (Multimodal)": MethodSpec(
            name="TobitGE-BO (Multimodal)",
            family="tobit",
            prior_keys=("esm2", "mpnn_full", "geo"),
            embedding_keys=("esm2", "mpnn"),
        ),
        "TobitGE-BO (ESM-2)": MethodSpec(
            name="TobitGE-BO (ESM-2)",
            family="tobit",
            prior_keys=("esm2",),
            embedding_keys=("esm2",),
        ),
        "TobitGE-BO (Seq)": MethodSpec(
            name="TobitGE-BO (Seq)",
            family="tobit",
            prior_keys=(),
            embedding_keys=(),
        ),
        # --- Standard Gaussian Processes ---
        "StdGP-UCB (Multimodal)": MethodSpec(
            name="StdGP-UCB (Multimodal)",
            family="stdgp",
            prior_keys=("esm2", "mpnn_full", "geo"),
            embedding_keys=("esm2", "mpnn"),
        ),
        "StdGP-UCB (ESM-2)": MethodSpec(
            name="StdGP-UCB (ESM-2)",
            family="stdgp",
            prior_keys=("esm2",),
            embedding_keys=("esm2",),
        ),
        "StdGP-UCB (Seq)": MethodSpec(
            name="StdGP-UCB (Seq)",
            family="stdgp",
            prior_keys=(),
            embedding_keys=(),
        ),
        "LogGP-UCB": MethodSpec(
            name="LogGP-UCB",
            family="loggp",
            prior_keys=(),
            embedding_keys=(),
        ),
        # --- Neural, Tree, Evolutionary, Zero-Shot & Random Baselines ---
        "RankMLP-UCB (Multimodal)": MethodSpec(
            name="RankMLP-UCB (Multimodal)",
            family="rankmlp",
            prior_keys=("esm2", "mpnn_full", "geo"),
            embedding_keys=("esm2", "mpnn"),
        ),
        "DNN-Ens-TS": MethodSpec(
            name="DNN-Ens-TS",
            family="dnnts",
            prior_keys=(),
            embedding_keys=(),
        ),
        "Boost-Ens-TS": MethodSpec(
            name="Boost-Ens-TS",
            family="boostts",
            prior_keys=(),
            embedding_keys=(),
        ),
        "AdaLead": MethodSpec(
            name="AdaLead",
            family="adalead",
            prior_keys=(),
            embedding_keys=(),
        ),
        "ProteinMPNN-ZeroShot": MethodSpec(
            name="ProteinMPNN-ZeroShot",
            family="zeroshot",
            zeroshot_key="mpnn_full",
        ),
        "ESM2-ZeroShot": MethodSpec(
            name="ESM2-ZeroShot",
            family="zeroshot",
            zeroshot_key="esm2",
        ),
        "Random": MethodSpec(
            name="Random",
            family="random",
        ),
    }


def _concat_flat_features(
    landscape: ProteinLandscape,
    prior_keys: Tuple[str, ...],
    embedding_keys: Tuple[str, ...],
) -> Tuple[np.ndarray, int, np.ndarray]:
    """Assemble flat `(X_all, n_add_dims, Z_all)` for non-StructRank baselines."""
    X_base, n_add = landscape.get_base_features()
    base_norm = X_base.astype(np.float32)
    sc0 = float(np.sqrt(np.mean(np.sum((base_norm - base_norm.mean(0)) ** 2, axis=1)) + 1e-6))
    blocks = [base_norm / max(sc0, 1e-3)]

    for ek in embedding_keys:
        if ek in landscape.embeddings:
            emb = landscape.embeddings[ek].astype(np.float32)
            sc = float(np.sqrt(np.mean(np.sum((emb - emb.mean(0)) ** 2, axis=1)) + 1e-6))
            blocks.append(emb / max(sc, 1e-3))

    X_all = np.hstack(blocks).astype(np.float32)

    z_cols = []
    for pk in prior_keys:
        if pk in landscape.priors and np.std(landscape.priors[pk]) > 1e-8:
            z_cols.append(standardize_prior_vector(landscape.priors[pk], mode="zscore"))
    Z_all = np.stack(z_cols, axis=1).astype(np.float64) if z_cols else np.zeros((landscape.n_variants, 0), dtype=np.float64)
    return X_all, n_add, Z_all


def run_single_campaign(
    landscape: ProteinLandscape,
    spec: MethodSpec,
    seed: int = 0,
    n_init: int = 8,
    n_rounds: int = 8,
    batch_size: int = 8,
    regime_name: str = "clean",
    bundle_cache: Optional[Dict[str, PoolFeatureBundle]] = None,
    record_diagnostics: bool = False,
) -> Dict[str, object]:
    """Execute one paired closed-loop ultra-low-N directed evolution campaign.

    All methods given the same `(landscape, seed, n_init)` start from the EXACT SAME
    initial random batch `init_idx` and experience the EXACT SAME assay oracle noise/drift.
    """
    t0 = time.perf_counter()
    N_pool = landscape.n_variants
    # Deterministic shared initial batch per seed
    rng_init = np.random.default_rng(seed * 10007 + 42)
    init_idx = rng_init.choice(N_pool, size=min(n_init, N_pool), replace=False).astype(np.int64)

    # Separate method RNG so method randomness never alters the shared initial seed
    rng_method = np.random.default_rng(seed * 31337 + 123)

    regime = ASSAY_REGIMES[regime_name]
    oracle = WetLabAssayOracle(regime, seed=seed, max_rounds=n_rounds + 2)

    seen_mask = np.zeros(N_pool, dtype=bool)
    seen_mask[init_idx] = True

    train_idx = init_idx.copy()
    y_obs = oracle.observe(landscape.y_true[init_idx], round_idx=0)
    rounds_obs = np.zeros(len(init_idx), dtype=np.int64)
    history: List[np.ndarray] = [init_idx.copy()]

    # Prepare features once per campaign (or reuse cache)
    bundle: Optional[PoolFeatureBundle] = None
    X_flat = Z_flat = None
    n_add = 0

    if spec.family == "structrank":
        b_key = f"{spec.prior_keys}|{spec.embedding_keys}|{spec.use_3d_contacts}"
        if bundle_cache is not None and b_key in bundle_cache:
            bundle = bundle_cache[b_key]
        else:
            bundle = build_feature_bundle(
                landscape,
                prior_keys=spec.prior_keys,
                embedding_keys=spec.embedding_keys,
                use_3d_contacts=spec.use_3d_contacts,
            )
            if bundle_cache is not None:
                bundle_cache[b_key] = bundle
    elif spec.family in ("tobit", "stdgp", "loggp", "rankmlp", "dnnts", "boostts", "adalead"):
        X_flat, n_add, Z_flat = _concat_flat_features(
            landscape,
            prior_keys=spec.prior_keys,
            embedding_keys=spec.embedding_keys,
        )

    round_diags: List[Dict[str, object]] = []

    for r in range(n_rounds):
        unseen_idx = np.where(~seen_mask)[0].astype(np.int64)
        if len(unseen_idx) == 0:
            break
        B = min(batch_size, len(unseen_idx))

        if spec.family == "random":
            next_batch = rng_method.choice(unseen_idx, size=B, replace=False).astype(np.int64)

        elif spec.family == "zeroshot":
            if spec.zeroshot_key == "mpnn_full":
                zs = landscape.priors["mpnn"] + landscape.priors["mpnn_epi"]
            else:
                zs = landscape.priors[spec.zeroshot_key]
            next_batch = select_topk_batch(zs, unseen_idx, B)

        elif spec.family == "structrank":
            assert bundle is not None
            cfg = RankGPConfig(
                use_contact_kernel=spec.use_contact_kernel,
                use_ard_priors=spec.use_ard_priors,
                learn_edge_multipliers=spec.learn_edge_multipliers,
                ess_multiplier=spec.ess_multiplier,
                top_heavy_alpha=spec.top_heavy_alpha,
                within_round_only=spec.within_round_only,
                estimate_round_drift=spec.estimate_round_drift,
                adaptive_dead_floor=spec.adaptive_dead_floor,
            )
            gp = StructRankGP(cfg)
            tr_b = bundle.slice_indices(train_idx)
            gp.fit(tr_b, y_obs, rounds_obs)

            unseen_b = bundle.slice_indices(unseen_idx)
            mu_u, sd_u = gp.predict(unseen_b, return_full_cov=False)

            mean_all = np.full(N_pool, -1e9, dtype=np.float64)
            std_all = np.zeros(N_pool, dtype=np.float64)
            mean_all[unseen_idx] = mu_u
            std_all[unseen_idx] = sd_u

            def _cov_fn(sub_idx: np.ndarray) -> np.ndarray:
                _, cov = gp.predict(bundle.slice_indices(sub_idx), return_full_cov=True)
                return cov

            if spec.acquisition == "hidpp":
                next_batch = select_hidpp_batch(
                    mean_all=mean_all,
                    std_all=std_all,
                    unseen_idx=unseen_idx,
                    cov_fn=_cov_fn,
                    batch_size=B,
                    round_idx=r,
                    n_rounds=n_rounds,
                    beta_init=spec.beta_init,
                    beta_final=spec.beta_final,
                )
            elif spec.acquisition == "bucb":
                next_batch = select_bucb_pe_batch(
                    mean_all=mean_all,
                    std_all=std_all,
                    unseen_idx=unseen_idx,
                    cov_fn=_cov_fn,
                    batch_size=B,
                    beta=1.5,
                )
            elif spec.acquisition == "ts":
                next_batch = select_joint_ts_batch(
                    mean_all=mean_all,
                    std_all=std_all,
                    unseen_idx=unseen_idx,
                    cov_fn=_cov_fn,
                    batch_size=B,
                    rng=rng_method,
                )
            elif spec.acquisition == "ucb":
                rho = float(r) / float(max(n_rounds - 1, 1))
                beta_t = spec.beta_init * (1.0 - rho) + spec.beta_final * rho
                next_batch = select_topk_batch(mean_all + beta_t * std_all, unseen_idx, B)
            else:
                raise ValueError(f"Unknown acquisition: {spec.acquisition}")

            if record_diagnostics:
                d_info = gp.get_diagnostics()
                d_info["round"] = r + 1
                d_info["n_train"] = len(train_idx)
                round_diags.append(d_info)

        elif spec.family == "tobit":
            assert X_flat is not None and Z_flat is not None
            model = TobitGEReferenceSurrogate(TobitReferenceConfig())
            next_batch = model.fit_and_select(
                X_all=X_flat,
                n_add_dims=n_add,
                Z_all=Z_flat,
                train_idx=train_idx,
                y_train=y_obs,
                rounds_train=rounds_obs,
                unseen_idx=unseen_idx,
                batch_size=B,
            )

        elif spec.family in ("stdgp", "loggp"):
            assert X_flat is not None and Z_flat is not None
            model = StandardGPBaseline(log_transform=(spec.family == "loggp"))
            next_batch = model.fit_and_select(
                X_all=X_flat,
                n_add_dims=n_add,
                Z_all=Z_flat,
                train_idx=train_idx,
                y_train=y_obs,
                unseen_idx=unseen_idx,
                batch_size=B,
            )

        elif spec.family in ("rankmlp", "dnnts"):
            assert X_flat is not None and Z_flat is not None
            mode = "rank_ucb" if spec.family == "rankmlp" else "dnn_ts"
            model = NeuralEnsembleBaseline(mode=mode)
            next_batch = model.fit_and_select(
                X_all=X_flat,
                Z_all=Z_flat,
                train_idx=train_idx,
                y_train=y_obs,
                unseen_idx=unseen_idx,
                batch_size=B,
                rng=rng_method,
            )

        elif spec.family == "boostts":
            assert X_flat is not None and Z_flat is not None
            model = BoostEnsembleTSBaseline()
            next_batch = model.fit_and_select(
                X_all=X_flat,
                Z_all=Z_flat,
                train_idx=train_idx,
                y_train=y_obs,
                unseen_idx=unseen_idx,
                batch_size=B,
                rng=rng_method,
            )

        elif spec.family == "adalead":
            assert X_flat is not None
            model = AdaLeadBaseline()
            next_batch = model.fit_and_select(
                X_all=X_flat,
                aa_idx=landscape.aa_idx,
                train_idx=train_idx,
                y_train=y_obs,
                unseen_idx=unseen_idx,
                batch_size=B,
                rng=rng_method,
            )
        else:
            raise ValueError(f"Unknown method family: {spec.family}")

        next_batch = np.asarray(next_batch, dtype=np.int64)
        seen_mask[next_batch] = True
        y_new = oracle.observe(landscape.y_true[next_batch], round_idx=r + 1)

        train_idx = np.concatenate([train_idx, next_batch])
        y_obs = np.concatenate([y_obs, y_new])
        rounds_obs = np.concatenate([rounds_obs, np.full(len(next_batch), r + 1, dtype=np.int64)])
        history.append(next_batch)

    summary, traj = compute_campaign_metrics(landscape.y_true, landscape.aa_idx, history)
    summary["dataset"] = landscape.name
    summary["method"] = spec.name
    summary["seed"] = int(seed)
    summary["regime"] = regime_name
    summary["wall_seconds"] = float(time.perf_counter() - t0)

    for row in traj:
        row["dataset"] = landscape.name
        row["method"] = spec.name
        row["seed"] = int(seed)
        row["regime"] = regime_name

    return {
        "summary": summary,
        "trajectory": traj,
        "diagnostics": round_diags,
    }
