# StructRank-BO

**Structure-Guided Multi-Prior Rank-Consistent Bayesian Optimization for Ultra-Low-N Directed Evolution**

[![Tests](https://img.shields.io/badge/pytest-11%20passed-brightgreen.svg)](tests/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Ultra-low-N (≤ 10 DBTL rounds, ≤ 100 total wet-lab variants)** multimodal active learning for protein directed evolution—unifying **3D backbone inverse folding (`ProteinMPNN`)**, **sequence evolution (`ESM-2 650M`)**, **3D residue contact-graph epistasis**, **exact monotonic-invariant preference Gaussian processes (zero warping parameters)**, and **horizon-aware `k-DPP` batch acquisition**, with a competitive **zero-GPU (`Geo+Seq`)** mode.
>
> *简体中文说明文档请见 [`README_ZH.md`](README_ZH.md).*

<p align="center">
  <img src="results/figures/fig0_workflow_overview.png" width="100%" alt="Overview of the StructRank-BO closed-loop ultra-low-N directed evolution framework"/>
</p>

---

## Motivation & Core Findings Across 10 Wet-Lab Landscapes (629,825 Variants)

In low-throughput biochemical directed evolution (HPLC, LC-MS, enzymatic kinetics, cell-based assays), experimentalists can often characterize **fewer than 100 variants across ≤ 10 small batches** (e.g., N<sub>0</sub> = 8 + 8 × 8 = 72 evaluations). Empirical analysis across **7 Caltech SSMuLA combinatorial libraries** (`GB1`, `TrpB4`, `TEV`, `T7`, `TrpB3A`, `TrpB3C`, `TrpB3D`) and **3 full-length ProteinGym multi-mutant DMS benchmarks** (`avGFP`, `AAV2`, `Pab1`; lengths 238–735 aa)—paired with residue-verified 3D RCSB PDB / AlphaFold2 wild-type structures (**100% mutated-site 3D coverage**)—reveals three decisive challenges:

1. **Extreme Sequence–Structure Complementarity & Negative Transfer:** On folding-governed `avGFP`, 3D `ProteinMPNN+Epi` achieves ρ = 0.688 (**6.3× higher** than sequence-only `ESM-2`'s ρ = 0.109); on conservation-governed `Pab1`, `ESM-2` achieves ρ = 0.693 (**2.3× higher** than `ProteinMPNN`'s ρ = 0.308); on catalytic `T7`, `ESM-2` is **negatively correlated (ρ = −0.038)**, causing severe negative transfer for fixed sequence-prior GPs.
2. **Ultra-Low-N Warping Overfitting & Multi-Round Drift:** Fitting multi-parameter nonlinear global-epistasis warps on N = 8–32 noisy points suffers high variance, while multi-round low-throughput campaigns experience nonlinear plate-to-plate calibration drift and heavy-tailed pipetting/well-swap outliers.
3. **3D Spatial Contact Sparsity & Small-Batch Clone Waste:** Only **7.4%–24.9%** of mutated residue pairs in full-length proteins lie within 10 Å C<sub>β</sub> physical contact, yet isotropic kernels treat all residue pairs uniformly; meanwhile static-β acquisition wastes tiny B = 8 batches on redundant clones.

<p align="center">
  <img src="results/figures/fig1_modality_complementarity_and_3d.png" width="96%" alt="Sequence vs 3D structure complementarity and 3D C_beta contact maps"/>
</p>

---

## Method Overview

Full mathematical derivations, proofs of Theorems 1–2, and extended tables are available in [`docs/technical_report.md`](docs/technical_report.md):

1. **Tri-Stream Structure + Sequence Priors & Exact 3D Pairwise Epistasis** ([`structures.py`](structrank_bo/data/structures.py), [`mpnn_extractor.py`](structrank_bo/data/mpnn_extractor.py), [`esm_extractor.py`](structrank_bo/data/esm_extractor.py)):
   - Verified semi-global alignment of wild-type 3D PDB / AlphaFold2 coordinates (100% mutated-site coverage, virtual tetrahedral C<sub>β</sub> for Glycine);
   - Pure-PyTorch **ProteinMPNN (`v_48_020`)** deterministic masked-marginal 3D log-odds + **exact 3D pairwise structural epistasis tensor** <i>J</i><sup>MPNN</sup><sub>pq</sub>(a, b) + 3D backbone embeddings;
   - **ESM-2 (650M)** masked-marginal log-odds + contextual delta embeddings;
   - Zero-GPU **3D Geo-Physics** prior combining burial-weighted BLOSUM62, core hydrophobicity, and steric clash penalties.
2. **Zero-Mode Non-Negative ARD Gating & 3D Contact-Graph Epistatic Kernel** ([`kernels.py`](structrank_bo/models/kernels.py)):
   - Squared non-negative ARD parameters (μ<sub>0,m</sub> = a<sub>m</sub>², τ<sub>m</sub> = b<sub>m</sub>²) with **zero-mode hyperprior** (no log-barrier at 0) + upper-tail softplus covariance ψ<sub>m</sub> = softplus(z̃<sub>m</sub>) / 1.5, blocking lethal-tail variance explosion, eliminating N = 8 collinear sign-flip overfitting, and automatically shutting off anti-correlated priors (`ESM-2 = 0.000` on `T7`);
   - Provably PSD **3D C<sub>β</sub> contact-weighted pairwise epistatic kernel** <i>K</i><sub>contact</sub>(<i>A</i><sub>pq</sub>(σ<sub>d</sub>)) + additive zero-mode ARD multimodal residual Matérn-5/2 kernels (strictly nesting the zero-GPU `Geo+Seq` model).
3. **Stratified ESS-Calibrated Top-Heavy Rank-Consistent Preference GP** ([`rank_gp.py`](structrank_bo/models/rank_gp.py), [`probit_math.py`](structrank_bo/models/probit_math.py)):
   - Zero warping parameters; tie-safe dead-floor & ceiling equivalence classes; 60%/40% stratified active-vs-active / active-vs-dead top-heavy ordinal pair weights calibrated to `O(N)` effective sample size; learnable cross-round drift variance σ<sub>drift</sub>² (plus exact `Within-Round` mode);
   - Globally strictly concave weighted Graph Laplacian Hessian solved in 6–9 damped Newton steps (`0.18s–0.34s` fit), Woodbury-free exact covariance without inverting rank-deficient <i>H</i>, depth-16 continued-fraction tail stabilization across <i>u</i> ∈ [−500, +500], 1-step implicit Laplace differentiation, and **exact `0.0` float64 invariance** to arbitrary strictly increasing global epistasis <i>g(y)</i> and round-specific drift <i>g<sub>r</sub>(y)</i>.
4. **Horizon-Aware Information-Directed `k-DPP` Acquisition (`H-IDPP`)** ([`hidpp.py`](structrank_bo/acquisition/hidpp.py)):
   - Anchors slot 0 to pure latent exploitation (argmax μ) and selects slots 1…B−1 via incremental `O(B²M)` Cholesky conditional determinant ratios <i>d</i><sub>2</sub>(<i>i</i> | <i>S</i>) = det(<i>C</i><sup>post</sup><sub>S∪{i}</sub>) / det(<i>C</i><sup>post</sup><sub>S</sub>) with horizon-scheduled β<sub>t</sub>: 2.0 → 0.45 and volume diversity γ<sub>t</sub>: 0.22 → 0.0.

---

## Benchmark Summary (3,633 Paired Real Wet-Lab Campaigns, N ≤ 96)

All methods share identical paired initial random batches per seed (primary protocol: N<sub>0</sub> = 8 + 8 rounds × 8 = 72 evaluations; zero synthetic neural oracles). To ensure maximum scientific rigor, we benchmark directly against both published `TobitGE-BO (ESM-2)` and a multimodal-upgraded `TobitGE-BO (Multimodal)` receiving the exact same ESM-2 + ProteinMPNN + Geo features.

### 1. Grand Unified 9-Protein Ultra-Low-N Benchmark (6 SSMuLA + 3 ProteinGym DMS = 1,440 Campaigns)

| Method | SSMuLA Max / Top-10 | DMS Max / Top-10 | **Grand Max** | **Grand Top-10** | **Grand Hit ≥ 80%** | Paired Wilcoxon <i>p</i> (Top-10) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **StructRank-BO (Multimodal)** | **0.6420 / 0.3928** | 0.6823 / 0.5229 | **0.6554** | **0.4362** | **35.6%** | Reference |
| `TobitGE-BO (Multimodal)` | 0.5778 / 0.3713 | 0.6725 / **0.5281** | 0.6093 | 0.4236 | 25.6% | p = 0.5255 |
| **StructRank-BO (Geo+Seq)**\*\* | 0.5703 / 0.3690 | **0.7330** / 0.5212 | **0.6246**\*\* | **0.4197**\*\* | **35.6%**\*\* | p = 0.7784 |
| `StdGP-UCB (Multimodal)` | 0.5772 / 0.3708 | 0.6509 / 0.5059 | 0.6017 | 0.4159 | 17.8% | p = 0.2025 |
| `TobitGE-BO (ESM-2)` | 0.5878 / 0.3264 | 0.6615 / 0.4911 | 0.6123 | 0.3813 | 30.0% | **p = 0.0086** |
| `StdGP-UCB (ESM-2)` | 0.5693 / 0.3009 | 0.6341 / 0.4828 | 0.5909 | 0.3615 | 30.0% | **p = 0.0008** |
| `ProteinMPNN-ZeroShot` | 0.6171 / 0.3102 | 0.5677 / 0.4370 | 0.6006 | 0.3525 | 22.2% | **p < 10⁻⁴** |
| `RankMLP-UCB (Multimodal)` | 0.4377 / 0.2820 | 0.6282 / 0.4825 | 0.5012 | 0.3488 | 13.3% | **p < 10⁻⁴** |
| `TobitGE-BO (Seq)` | 0.4383 / 0.2760 | 0.5849 / 0.4451 | 0.4872 | 0.3323 | 12.2% | **p < 10⁻⁴** |
| `ESM2-ZeroShot` | 0.5942 / 0.3236 | 0.4300 / 0.3325 | 0.5394 | 0.3266 | 22.2% | **p = 0.0001** |
| `AdaLead` | 0.4105 / 0.2288 | 0.6450 / 0.5096 | 0.4887 | 0.3224 | 17.8% | **p < 10⁻⁴** |
| `Random` | 0.2394 / 0.0714 | 0.5487 / 0.3935 | 0.3425 | 0.1788 | 2.2% | **p < 10⁻⁴** |

*(\*\*Highest Grand Max, Grand Top-10, Grand AUC `0.5387`, and Grand Hit-80% among all zero-GPU methods—even outperforming GPU `TobitGE-BO (ESM-2)` and GPU `StdGP-UCB (Multimodal)`!)*

<p align="center">
  <img src="results/figures/fig3_grand_unified_summary.png" width="96%" alt="Grand unified 9-protein ultra-low-N benchmark summary"/>
</p>
<p align="center">
  <img src="results/figures/fig2_ssmu_trajectories.png" width="94%" alt="SSMuLA combinatorial multi-round trajectories"/>
</p>
<p align="center">
  <img src="results/figures/fig4_proteingym_fulllength.png" width="94%" alt="ProteinGym full-length DMS ultra-low-N benchmarks"/>
</p>

### 2. Multi-Round Wet-Lab Stress Tests (1,280 Campaigns), 9-Stage Ablations & Budget Sensitivity (600 Campaigns)

* **Multi-Round Stress Tests (`nonlinear_round_drift`, `lod_005_ceil_035`, `heavy_tail_outliers`, `wetlab_combined`):** `StructRank-BO (Within-Round)` (`0.6675` Max, `0.5260` Top-10, `44.5%` Hit-80%) and `StructRank-BO (Multimodal)` (`0.6572` Max, `0.5165` Top-10, **`48.4%` Hit-80%**) sweep **#1 and #2 overall**, achieving **+18.8 to +21.9 pp higher Hit-80%** than `TobitGE-BO (Multimodal)` (`29.7%`) and `TobitGE-BO (ESM-2)` (`26.6%`, p = 0.0018), and outperforming `TobitGE-BO` even under pure `LOD=0.05 + Ceiling=0.35` censoring (`0.5143` vs `0.5061 / 0.4509`).
* **9-Stage Controlled Ablation Staircase & Mechanistic 3D Attribution:** Discovery climbs monotonically from `StdGP (Seq)` (`0.2989` Top-10 / `0.4319` Max) → `+ RankGP` (`0.3321`) → `+ 3D Contact Kernel` (`0.3420`) → `+ H-IDPP + Geo (Zero-GPU)` (`0.4083` / `0.5716` Max) → `+ Multimodal Equal` (`0.4591`) → **`Full StructRank-BO (Multimodal + ARD)` (`0.4803` Top-10 / `0.6322` Max)**, while autonomously driving anti-correlated `ESM-2` to `0.000` on `T7` and recovering known 3D epistatic hubs (`GB1 G41–V54` 4.7 Å, `TrpB4 V227–S228` 5.9 Å).
* **Ultra-Low-N Budget Sweep (N ∈ {44, 56, 72, 82, 96}, ≤ 10 rounds) & Exact Invariance:** Leads across budgets up to `0.7353` Max / `0.5982` Top-10 / `50.0%` Hit-80% at N = 96 (2× `TobitGE (Multimodal)` `25.0%`), with verified **`0.0` float64 prediction error** across Cubic, Exponential, Logarithmic, and Sigmoid monotonic warps and `0.18s–0.34s` single-core Laplace fit time.

<p align="center">
  <img src="results/figures/fig5_wetlab_stress_tests.png" width="94%" alt="Multi-round wet-lab stress tests"/>
</p>
<p align="center">
  <img src="results/figures/fig6_ablations_and_mechanisms.png" width="96%" alt="9-stage ablations, ARD modality arbitration, and 3D epistasis attribution"/>
</p>
<p align="center">
  <img src="results/figures/fig7_sensitivity_and_theory.png" width="96%" alt="Ultra-low-N budget sweep, Newton runtime scaling, and exact monotonic invariance audit"/>
</p>

---

## Quickstart & Reproducibility

```bash
pip install -r requirements.txt
pip install -e . --no-deps

# 1. Run all 11 mathematical, invariance, 3D alignment & end-to-end unit tests
pytest -v tests/

# 2. Download SSMuLA + ProteinGym datasets and verify 100% 3D PDB/AF2 alignments
python scripts/prepare_data.py

# 3. Extract multimodal ESM-2 (650M) + ProteinMPNN (v_48_020) + 3D geometry caches on GPU
python scripts/extract_multimodal.py

# 4. Reproduce all 5 ultra-low-N benchmark suites + all 8 publication figures (PNG/PDF/SVG)
python scripts/run_all.py --workers 8 --n_seeds 10

# 5. Wet-lab CLI: recommend next-round batch from your own multi-round experimental CSV
python scripts/recommend_next_round.py --dataset GB1 --observed_csv my_rounds.csv --batch_size 8
```

---

## Repository Structure

```text
structrank-bo/
├── structrank_bo/
│   ├── data/                   # structures.py (PDB/AF2 NW alignment), mpnn_extractor.py, esm_extractor.py,
│   │                           # encodings.py, landscapes.py, dms_loader.py, cache_loader.py, assay_simulator.py
│   ├── models/                 # probit_math.py, kernels.py (3D Contact + Zero-Mode ARD), rank_gp.py,
│   │                           # tobit_reference.py (faithful TobitGE-BO), baselines.py
│   ├── acquisition/            # hidpp.py (Horizon-Aware Information-Directed k-DPP, BUCB-PE, Joint TS)
│   └── benchmark/              # runner.py, parallel.py, metrics.py
├── scripts/                    # prepare_data, extract_multimodal, run_{main_benchmark,proteingym,stress_tests,
│                               # ablations,sensitivity,all}, recommend_next_round, generate_{workflow_,}figures
├── tests/                      # 11 unit tests verifying Theorems 1-2, implicit gradients, 3D contacts & e2e
├── docs/
│   ├── technical_report.md     # Complete derivations, proofs, extended tables & 3D mechanistic analysis
│   └── superpowers/specs/      # Architecture & design specification
└── results/                    # Benchmark CSVs & 8 publication-grade 300 DPI figures (PNG + PDF + SVG)
```

---

## Citation

```bibtex
@software{structrankbo2026,
  title   = {StructRank-BO: Structure-Guided Multi-Prior Rank-Consistent Bayesian Optimization for Ultra-Low-N Directed Evolution},
  year    = {2026},
  url     = {https://github.com/s1532289309-oss/structrank-bo},
  note    = {Ultra-low-N multimodal structure-sequence active learning for protein engineering}
}
```
