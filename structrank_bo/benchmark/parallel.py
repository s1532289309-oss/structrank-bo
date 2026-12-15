"""Parallel multi-process campaign executor shared by all 5 StructRank-BO benchmark suites."""

from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import pandas as pd

from structrank_bo.benchmark.runner import MethodSpec

# Per-worker cached landscape & feature bundles (populated once per process per dataset)
_WORKER_LANDSCAPE_CACHE: Dict[str, object] = {}
_WORKER_BUNDLE_CACHE: Dict[str, Dict[str, object]] = {}


def _worker_init() -> None:
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    import torch

    torch.set_num_threads(1)


def _worker_run_task(task: Tuple[str, str, MethodSpec, int, int, int, int, str, bool]) -> Dict[str, object]:
    data_dir, dataset, spec, seed, n_init, n_rounds, batch_size, regime_name, record_diag = task
    from structrank_bo.data.cache_loader import load_cached_landscape
    from structrank_bo.benchmark.runner import run_single_campaign

    key = f"{data_dir}::{dataset}"
    if key not in _WORKER_LANDSCAPE_CACHE:
        _WORKER_LANDSCAPE_CACHE[key] = load_cached_landscape(dataset, data_dir=data_dir)
        _WORKER_BUNDLE_CACHE[key] = {}

    ls = _WORKER_LANDSCAPE_CACHE[key]
    b_cache = _WORKER_BUNDLE_CACHE[key]
    return run_single_campaign(
        landscape=ls,
        spec=spec,
        seed=seed,
        n_init=n_init,
        n_rounds=n_rounds,
        batch_size=batch_size,
        regime_name=regime_name,
        bundle_cache=b_cache,
        record_diagnostics=record_diag,
    )


def execute_parallel_campaigns(
    tasks: Sequence[Tuple[str, str, MethodSpec, int, int, int, int, str, bool]],
    max_workers: int = 8,
    label: str = "benchmark",
) -> Tuple[pd.DataFrame, pd.DataFrame, List[Dict[str, object]]]:
    """Run a list of campaign tasks across `max_workers` CPU processes with progress logging."""
    total = len(tasks)
    if total == 0:
        return pd.DataFrame(), pd.DataFrame(), []

    t0 = time.perf_counter()
    summaries: List[Dict[str, object]] = []
    trajectories: List[Dict[str, object]] = []
    all_diags: List[Dict[str, object]] = []

    if max_workers <= 1:
        _worker_init()
        for idx, task in enumerate(tasks, 1):
            res = _worker_run_task(task)
            summaries.append(res["summary"])
            trajectories.extend(res["trajectory"])
            if res["diagnostics"]:
                for d in res["diagnostics"]:
                    d_copy = dict(d)
                    d_copy["dataset"] = task[1]
                    d_copy["method"] = task[2].name
                    d_copy["seed"] = task[3]
                    d_copy["regime"] = task[7]
                    all_diags.append(d_copy)
            if idx % max(1, total // 10) == 0 or idx == total:
                print(
                    f"  [{label}] {idx}/{total} ({100.0 * idx / total:5.1f}%) | "
                    f"elapsed={time.perf_counter() - t0:.1f}s",
                    flush=True,
                )
    else:
        with ProcessPoolExecutor(max_workers=max_workers, initializer=_worker_init) as ex:
            fut_to_task = {ex.submit(_worker_run_task, t): t for t in tasks}
            done = 0
            log_every = max(1, total // 12)
            for fut in as_completed(fut_to_task):
                t = fut_to_task[fut]
                res = fut.result()
                summaries.append(res["summary"])
                trajectories.extend(res["trajectory"])
                if res["diagnostics"]:
                    for d in res["diagnostics"]:
                        d_copy = dict(d)
                        d_copy["dataset"] = t[1]
                        d_copy["method"] = t[2].name
                        d_copy["seed"] = t[3]
                        d_copy["regime"] = t[7]
                        all_diags.append(d_copy)
                done += 1
                if done % log_every == 0 or done == total:
                    elapsed = time.perf_counter() - t0
                    rate = done / max(elapsed, 1e-6)
                    eta = (total - done) / max(rate, 1e-6)
                    print(
                        f"  [{label}] {done}/{total} ({100.0 * done / total:5.1f}%) | "
                        f"elapsed={elapsed:.1f}s | eta={eta:.1f}s",
                        flush=True,
                    )

    df_raw = pd.DataFrame(summaries)
    df_traj = pd.DataFrame(trajectories)
    return df_raw, df_traj, all_diags
