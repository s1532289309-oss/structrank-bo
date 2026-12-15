"""One-click full reproduction pipeline for StructRank-BO (data -> multimodal GPU extraction ->
all 5 ultra-low-N benchmark suites -> 8 publication-grade figures).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path


def _run_step(cmd: list[str], title: str) -> None:
    print(f"\n{'=' * 78}\n>>> {title}\n{'=' * 78}", flush=True)
    t0 = time.perf_counter()
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Step failed ({res.returncode}): {' '.join(cmd)}")
    print(f"<<< Completed '{title}' in {time.perf_counter() - t0:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full StructRank-BO benchmark & figure pipeline.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--n_seeds", type=int, default=10)
    parser.add_argument("--skip_prepare", action="store_true")
    parser.add_argument("--skip_extract", action="store_true")
    args = parser.parse_args()

    py = sys.executable
    if not args.skip_prepare:
        _run_step([py, "scripts/prepare_data.py"], "Step 1: Prepare Datasets & 3D PDB Structures")
    if not args.skip_extract:
        _run_step([py, "scripts/extract_multimodal.py"], "Step 2: GPU Multimodal Extraction (ESM-2 + ProteinMPNN)")

    _run_step(
        [py, "scripts/run_main_benchmark.py", "--n_seeds", str(args.n_seeds), "--workers", str(args.workers)],
        "Step 3 (Suite 1): Main Ultra-Low-N Combinatorial Benchmark (SSMuLA)",
    )
    _run_step(
        [py, "scripts/run_proteingym.py", "--n_seeds", str(args.n_seeds), "--workers", str(args.workers)],
        "Step 4 (Suite 2): Full-Length ProteinGym DMS Ultra-Low-N Benchmark",
    )
    _run_step(
        [py, "scripts/run_stress_tests.py", "--n_seeds", str(max(6, args.n_seeds - 2)), "--workers", str(args.workers)],
        "Step 5 (Suite 3): Multi-Round Wet-Lab Assay Stress Tests",
    )
    _run_step(
        [py, "scripts/run_ablations.py", "--n_seeds", str(max(6, args.n_seeds - 2)), "--workers", str(args.workers)],
        "Step 6 (Suite 4): 9-Stage Ablations, ARD Trajectories & 3D Attribution",
    )
    _run_step(
        [py, "scripts/run_sensitivity.py", "--n_seeds", str(max(4, args.n_seeds - 4)), "--workers", str(args.workers)],
        "Step 7 (Suite 5): Ultra-Low-N Budget Sensitivity & Profiling",
    )
    if Path("scripts/generate_figures.py").exists():
        _run_step([py, "scripts/generate_figures.py"], "Step 8: Generate 8 Publication-Grade Figures")


if __name__ == "__main__":
    main()
