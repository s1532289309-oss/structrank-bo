"""Benchmark runner and evaluation metrics."""

from .metrics import compute_campaign_metrics, mean_pairwise_hamming, ndcg_at_k, paired_wilcoxon_table
from .runner import MethodSpec, get_standard_methods, run_single_campaign

__all__ = [
    "compute_campaign_metrics",
    "mean_pairwise_hamming",
    "ndcg_at_k",
    "paired_wilcoxon_table",
    "MethodSpec",
    "get_standard_methods",
    "run_single_campaign",
]
