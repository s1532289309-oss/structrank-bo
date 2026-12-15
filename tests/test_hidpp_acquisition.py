"""Unit tests for Horizon-Aware Information-Directed k-DPP (`H-IDPP`) batch acquisition."""

from __future__ import annotations

import numpy as np

from structrank_bo.acquisition.hidpp import select_hidpp_batch, select_topk_batch


def test_hidpp_anchors_slot0_and_avoids_clone_redundancy() -> None:
    rng = np.random.default_rng(0)
    N = 100
    # Construct 10 distinct clusters of 10 near-identical clones each
    Z = np.zeros((N, 10), dtype=np.float64)
    for c in range(10):
        Z[c * 10 : (c + 1) * 10, c] = 1.0
    Z += 0.02 * rng.normal(size=Z.shape)
    cov_full = Z @ Z.T + 1e-3 * np.eye(N)

    # Cluster 0 has highest mean (10 near-clones), Clusters 1..7 have slightly lower mean
    mean = np.zeros(N)
    for c in range(10):
        mean[c * 10 : (c + 1) * 10] = 2.0 - 0.08 * c + rng.uniform(0.0, 0.01, size=10)
    std = np.sqrt(np.diag(cov_full))
    unseen = np.arange(N, dtype=np.int64)

    def cov_fn(idx: np.ndarray) -> np.ndarray:
        return cov_full[np.ix_(idx, idx)]

    batch_hidpp = select_hidpp_batch(
        mean_all=mean, std_all=std, unseen_idx=unseen, cov_fn=cov_fn,
        batch_size=8, round_idx=0, n_rounds=8,
    )
    batch_topk = select_topk_batch(mean + 1.5 * std, unseen, batch_size=8)

    # 1. Exact uniqueness and slot-0 anchor == argmax mean
    assert len(batch_hidpp) == 8
    assert len(set(batch_hidpp.tolist())) == 8
    assert batch_hidpp[0] == int(np.argmax(mean))

    # 2. H-IDPP covers far more distinct clusters & higher log-det diversity than marginal top-k!
    clusters_hidpp = len(set(int(i // 10) for i in batch_hidpp))
    clusters_topk = len(set(int(i // 10) for i in batch_topk))
    assert clusters_hidpp >= 6
    assert clusters_hidpp > clusters_topk

    sign_h, logdet_h = np.linalg.slogdet(cov_fn(batch_hidpp))
    sign_t, logdet_t = np.linalg.slogdet(cov_fn(batch_topk))
    assert sign_h > 0 and sign_t > 0
    assert logdet_h > logdet_t + 5.0
