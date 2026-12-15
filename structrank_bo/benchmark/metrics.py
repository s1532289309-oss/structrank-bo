"""Evaluation metrics and paired nonparametric statistical tests for ultra-low-N ALDE."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon


def mean_pairwise_hamming(aa_idx_sub: np.ndarray) -> float:
    """Normalized mean pairwise Hamming distance in [0, 1] across a set of variants."""
    n, L = aa_idx_sub.shape
    if n < 2 or L == 0:
        return 0.0
    # Compute exact mean pairwise difference across columns without O(n^2 L) blowup
    diff_sum = 0.0
    for k in range(L):
        counts = np.bincount(aa_idx_sub[:, k], minlength=20).astype(np.float64)
        # Number of differing pairs at site k = n*(n-1)/2 - sum_a c_a*(c_a-1)/2
        same_pairs = 0.5 * np.sum(counts * (counts - 1.0))
        total_pairs = 0.5 * n * (n - 1.0)
        diff_sum += (total_pairs - same_pairs) / total_pairs
    return float(diff_sum / L)


def ndcg_at_k(y_true: np.ndarray, scores: np.ndarray, k: int = 10) -> float:
    """Normalized Discounted Cumulative Gain @ k."""
    k_eff = min(int(k), len(y_true))
    if k_eff <= 0:
        return 0.0
    order = np.argsort(-scores)[:k_eff]
    ideal = np.argsort(-y_true)[:k_eff]
    disc = 1.0 / np.log2(np.arange(2, k_eff + 2))
    dcg = float(np.sum(y_true[order] * disc))
    idcg = float(np.sum(y_true[ideal] * disc))
    return dcg / max(idcg, 1e-12)


def compute_campaign_metrics(
    y_true_all: np.ndarray,
    aa_idx_all: np.ndarray,
    selected_history: List[np.ndarray],
) -> Tuple[Dict[str, float], List[Dict[str, float]]]:
    """Compute final summary metrics and round-by-round trajectory metrics for one campaign.

    Note: All metrics are evaluated strictly on hidden ground-truth `y_true_all` in [0, 1].
    """
    global_max = float(np.max(y_true_all))
    q99 = float(np.quantile(y_true_all, 0.99))

    cum_idx_list: List[int] = []
    traj: List[Dict[str, float]] = []
    max_curve: List[float] = []
    top10_curve: List[float] = []

    for r_idx, batch in enumerate(selected_history):
        cum_idx_list.extend(int(i) for i in batch)
        cum_arr = np.asarray(cum_idx_list, dtype=np.int64)
        y_cum = y_true_all[cum_arr]

        cur_max = float(np.max(y_cum))
        k10 = min(10, len(y_cum))
        cur_top10 = float(np.mean(np.sort(y_cum)[-k10:]))
        k5 = min(5, len(y_cum))
        cur_top5 = float(np.mean(np.sort(y_cum)[-k5:]))
        n_top1pct = int(np.sum(y_cum >= q99))

        max_curve.append(cur_max)
        top10_curve.append(cur_top10)

        traj.append({
            "round": int(r_idx),
            "n_evals": int(len(cum_arr)),
            "best_so_far": cur_max,
            "top5_mean": cur_top5,
            "top10_mean": cur_top10,
            "n_top1pct_hits": n_top1pct,
        })

    final_cum = np.asarray(cum_idx_list, dtype=np.int64)
    y_final = y_true_all[final_cum]
    top10_idx = final_cum[np.argsort(-y_final)[: min(10, len(final_cum))]]

    # Normalized area under best-so-far curve across active rounds (r >= 1)
    auc_max = float(np.mean(max_curve[1:])) if len(max_curve) > 1 else max_curve[0]
    auc_top10 = float(np.mean(top10_curve[1:])) if len(top10_curve) > 1 else top10_curve[0]

    # Active-round batch diversity (mean pairwise Hamming across active selections)
    active_batches = selected_history[1:] if len(selected_history) > 1 else selected_history
    batch_divs = [mean_pairwise_hamming(aa_idx_all[b]) for b in active_batches if len(b) >= 2]

    summary = {
        "final_max": float(max_curve[-1]),
        "final_top5": float(traj[-1]["top5_mean"]),
        "final_top10": float(top10_curve[-1]),
        "auc_max": auc_max,
        "auc_top10": auc_top10,
        "hit_80": float(max_curve[-1] >= 0.80 * global_max),
        "hit_90": float(max_curve[-1] >= 0.90 * global_max),
        "n_top1pct_hits": float(traj[-1]["n_top1pct_hits"]),
        "top10_diversity": mean_pairwise_hamming(aa_idx_all[top10_idx]),
        "mean_batch_diversity": float(np.mean(batch_divs)) if batch_divs else 0.0,
        "n_total_evals": float(len(final_cum)),
    }
    return summary, traj


def paired_wilcoxon_table(
    df_runs: pd.DataFrame,
    ref_method: str,
    metric: str = "final_top10",
    group_cols: Tuple[str, ...] = ("dataset", "seed"),
) -> pd.DataFrame:
    """Compute paired two-sided Wilcoxon signed-rank p-values of every method vs `ref_method`."""
    ref_df = df_runs[df_runs["method"] == ref_method].set_index(list(group_cols))[metric]
    rows = []
    for method, grp in df_runs.groupby("method"):
        sub = grp.set_index(list(group_cols))[metric]
        common = ref_df.index.intersection(sub.index)
        if len(common) == 0:
            continue
        a = ref_df.loc[common].values.astype(np.float64)
        b = sub.loc[common].values.astype(np.float64)
        diff = a - b
        mean_diff = float(np.mean(diff))
        win_rate = float(np.mean(a > b + 1e-12))
        if method == ref_method or np.all(np.abs(diff) < 1e-12):
            pval = 1.0
        else:
            try:
                pval = float(wilcoxon(a, b, zero_method="wilcox", alternative="two-sided").pvalue)
            except ValueError:
                pval = 1.0
        rows.append({
            "method": method,
            "n_pairs": len(common),
            f"mean_{metric}": float(np.mean(b)),
            f"delta_vs_{ref_method}": -mean_diff,
            "ref_win_rate": win_rate,
            "wilcoxon_p": pval,
        })
    return pd.DataFrame(rows).sort_values(f"mean_{metric}", ascending=False)
