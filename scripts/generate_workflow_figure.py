"""Generate Figure 0: High-Resolution Publication-Grade Architecture Overview of StructRank-BO.

Produces `results/figures/fig0_workflow_overview.{png,pdf,svg}` using Matplotlib vector graphics
with editable text (pdf.fonttype=42, svg.fonttype='none'), NMI/Nature-style restrained palette,
and clean 4-stage visual narrative showing exact differentiation in the ultra-low-N regime.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
})


def _rounded_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    fc: str,
    ec: str,
    lw: float = 1.4,
    radius: float = 0.018,
    zorder: int = 2,
) -> patches.FancyBboxPatch:
    box = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(box)
    return box


def _arrow(
    ax,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color: str = "#334155",
    lw: float = 1.6,
    rad: float = 0.0,
    style: str = "-|>",
) -> None:
    arr = patches.FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle=f"{style},head_length=6.5,head_width=4.0",
        color=color,
        linewidth=lw,
        zorder=5,
    )
    ax.add_patch(arr)


def generate_workflow_figure(out_dir: Path = Path("results/figures")) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(14.5, 6.2), dpi=300, facecolor="white")
    ax = fig.add_axes([0.01, 0.02, 0.98, 0.96])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Title bar
    ax.text(
        0.50,
        0.962,
        "StructRank-BO: Structure-Guided Multi-Prior Rank-Consistent Bayesian Optimization for Ultra-Low-N Directed Evolution",
        ha="center",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        color="#0F172A",
    )
    ax.text(
        0.50,
        0.922,
        "Closed-loop protein engineering strictly within <=10 DBTL rounds and <=100 variants (primary protocol: N0 = 8 + 8 rounds x 8 = 72 wet-lab evaluations)",
        ha="center",
        va="center",
        fontsize=8.8,
        color="#475569",
    )

    # =========================================================================
    # STAGE 1: Tri-Stream Structure + Sequence Multimodal Extraction (Left)
    # =========================================================================
    _rounded_box(ax, 0.015, 0.14, 0.225, 0.73, fc="#F8FAFC", ec="#94A3B8", lw=1.3, radius=0.016)
    ax.text(0.1275, 0.842, "1. Structure + Sequence Priors", ha="center", va="center",
            fontsize=10.0, fontweight="bold", color="#0F4D92")
    ax.text(0.1275, 0.808, "Verified 3D PDB/AF2 Alignment (100% Site Cov.)", ha="center", va="center",
            fontsize=7.6, color="#475569")

    # Box 1a: Sequence Expert
    _rounded_box(ax, 0.030, 0.61, 0.195, 0.165, fc="#EFF6FF", ec="#3775BA", lw=1.2, radius=0.012)
    ax.text(0.1275, 0.745, "Sequence Evolutionary Expert", ha="center", va="center",
            fontsize=8.4, fontweight="bold", color="#0F4D92")
    ax.text(0.1275, 0.695, "ESM-2 (650M) Masked Marginals\nz_ESM2(x) + Contextual phi_ESM2",
            ha="center", va="center", fontsize=7.5, color="#1E3A5F", linespacing=1.35)
    ax.text(0.1275, 0.632, "Strong on conservation (Pab1, TrpB)", ha="center", va="center",
            fontsize=6.9, style="italic", color="#3775BA")

    # Box 1b: 3D Inverse Folding Expert
    _rounded_box(ax, 0.030, 0.405, 0.195, 0.175, fc="#F0FDFA", ec="#0F766E", lw=1.2, radius=0.012)
    ax.text(0.1275, 0.550, "3D Inverse-Folding Expert", ha="center", va="center",
            fontsize=8.4, fontweight="bold", color="#0F766E")
    ax.text(0.1275, 0.492, "ProteinMPNN (v_48_020)\nz_MPNN + Pairwise 3D Epistasis J_pq\n+ 3D Backbone Embeddings phi_MPNN",
            ha="center", va="center", fontsize=7.3, color="#134E4A", linespacing=1.28)
    ax.text(0.1275, 0.425, "Strong on fold/packing (avGFP, GB1)", ha="center", va="center",
            fontsize=6.9, style="italic", color="#0F766E")

    # Box 1c: 3D Contact Geometry & Zero-GPU Physics
    _rounded_box(ax, 0.030, 0.17, 0.195, 0.205, fc="#FEFCE8", ec="#B45309", lw=1.2, radius=0.012)
    ax.text(0.1275, 0.345, "3D Contact Graph & Geo Physics", ha="center", va="center",
            fontsize=8.4, fontweight="bold", color="#92400E")
    ax.text(0.1275, 0.275, "C_beta Distance Matrix D_pq (A)\nContact Adjacency A_pq = exp(-D^2/2s_d^2)\nBurial CN10, HSE & Clash Prior z_geo",
            ha="center", va="center", fontsize=7.3, color="#78350F", linespacing=1.30)
    ax.text(0.1275, 0.193, "Enables zero-GPU Geo+Seq mode", ha="center", va="center",
            fontsize=6.9, style="italic", color="#B45309")

    # =========================================================================
    # STAGE 2: Structured Kernel & ARD Multi-Prior Arbitration (Middle-Left)
    # =========================================================================
    _rounded_box(ax, 0.268, 0.14, 0.232, 0.73, fc="#F8FAFC", ec="#94A3B8", lw=1.3, radius=0.016)
    ax.text(0.384, 0.842, "2. 3D Contact & ARD Prior Kernel", ha="center", va="center",
            fontsize=10.0, fontweight="bold", color="#0F4D92")
    ax.text(0.384, 0.808, "K_total = K_prior + K_site + K_contact + K_res", ha="center", va="center",
            fontsize=7.6, color="#475569")

    # Box 2a: Analytically Marginalized ARD Multi-Prior
    _rounded_box(ax, 0.283, 0.565, 0.202, 0.21, fc="#FDF2F8", ec="#9D174D", lw=1.2, radius=0.012)
    ax.text(0.384, 0.745, "Non-Negative ARD Prior Gate", ha="center", va="center",
            fontsize=8.3, fontweight="bold", color="#9D174D")
    ax.text(0.384, 0.675, "mu0_m >= 0 (collinearity-immune cone)\nK_prior = Sum_m tau_m^2 psi_m(x) psi_m(x')",
            ha="center", va="center", fontsize=7.1, color="#831843", linespacing=1.35)
    ax.text(0.384, 0.598, "Propagates modality disagreement to sigma(x)\n& shrinks anti-correlated priors (tau_m -> 0)",
            ha="center", va="center", fontsize=7.0, color="#6B21A8", linespacing=1.25)

    # Box 2b: 3D Contact-Graph Pairwise Epistasis Kernel
    _rounded_box(ax, 0.283, 0.34, 0.202, 0.195, fc="#ECFDF5", ec="#047857", lw=1.2, radius=0.012)
    ax.text(0.384, 0.505, "3D Contact-Graph Epistatic Kernel", ha="center", va="center",
            fontsize=8.3, fontweight="bold", color="#047857")
    ax.text(0.384, 0.435, "K_contact ~ Sum_{p<q} A_pq(sigma_d)\n            * k_aa(x_p,x'_p) k_aa(x_q,x'_q)",
            ha="center", va="center", fontsize=7.4, color="#065F46", linespacing=1.32)
    ax.text(0.384, 0.365, "Focuses ultra-low-N capacity on spatially\nproximal residue couplings + edge attribution",
            ha="center", va="center", fontsize=7.0, color="#047857", linespacing=1.25)

    # Box 2c: Site Additive + Multimodal Residual
    _rounded_box(ax, 0.283, 0.17, 0.202, 0.14, fc="#EEF2FF", ec="#4338CA", lw=1.2, radius=0.012)
    ax.text(0.384, 0.282, "Site Main-Effect + Residual Matern-5/2", ha="center", va="center",
            fontsize=8.1, fontweight="bold", color="#3730A3")
    ax.text(0.384, 0.215, "Georgiev-blended K_site + ARD block-weighted\nMatern-5/2 over [phi_seq | phi_ESM2 | phi_MPNN]",
            ha="center", va="center", fontsize=7.1, color="#312E81", linespacing=1.30)

    # =========================================================================
    # STAGE 3: Non-Parametric ESS Rank-Consistent GP Inference (Middle-Right)
    # =========================================================================
    _rounded_box(ax, 0.528, 0.14, 0.228, 0.73, fc="#F8FAFC", ec="#94A3B8", lw=1.3, radius=0.016)
    ax.text(0.642, 0.842, "3. Rank-Consistent Preference GP", ha="center", va="center",
            fontsize=10.0, fontweight="bold", color="#B64342")
    ax.text(0.642, 0.808, "Zero Warping Params | Exact Invariance", ha="center", va="center",
            fontsize=7.6, color="#475569")

    # Box 3a: Tie-Safe Top-Heavy ESS Pairwise Graph
    _rounded_box(ax, 0.543, 0.565, 0.198, 0.21, fc="#FEF2F2", ec="#B64342", lw=1.2, radius=0.012)
    ax.text(0.642, 0.745, "Stratified ESS Top-Heavy Pairs", ha="center", va="center",
            fontsize=8.3, fontweight="bold", color="#991B1B")
    ax.text(0.642, 0.675, "60% Active-vs-Active + 40% Active-vs-Dead\nw_ij ~ DCG(rank_i), Sum w_ij = kappa N_info\nTie classes: dead floor & ceiling ties",
            ha="center", va="center", fontsize=7.1, color="#7F1D1D", linespacing=1.32)
    ax.text(0.642, 0.590, "Prevents O(N^2) posterior collapse!", ha="center", va="center",
            fontsize=7.0, fontweight="bold", color="#B64342")

    # Box 3b: Drift-Aware Probit Likelihood & Laplace Newton
    _rounded_box(ax, 0.543, 0.34, 0.198, 0.195, fc="#FFF7ED", ec="#C2410C", lw=1.2, radius=0.012)
    ax.text(0.642, 0.505, "Drift-Aware Laplace & Implicit Diff", ha="center", va="center",
            fontsize=8.2, fontweight="bold", color="#9A3412")
    ax.text(0.642, 0.432, "Within: sigma_w = 1  |  Cross: sqrt(1+s_drift^2)\nPSD Graph Laplacian H(f) >= 0\nDamped Newton (6-8 iters) + 1-Step IFT",
            ha="center", va="center", fontsize=7.2, color="#7C2D12", linespacing=1.30)
    ax.text(0.642, 0.362, "Depth-16 CF tail exact on u in [-500, 500]", ha="center", va="center",
            fontsize=6.9, style="italic", color="#C2410C")

    # Box 3c: Exact Theoretical Guarantees Badge
    _rounded_box(ax, 0.543, 0.17, 0.198, 0.14, fc="#F1F5F9", ec="#334155", lw=1.2, radius=0.012)
    ax.text(0.642, 0.282, "Exact Invariance Guarantees", ha="center", va="center",
            fontsize=8.2, fontweight="bold", color="#0F172A")
    ax.text(0.642, 0.215, "Thm 1: Strictly concave unique MAP f*\nThm 2: Exact invariance (<1e-10) to arbitrary\nmonotonic epistasis g(y) & round drift g_r(y)",
            ha="center", va="center", fontsize=7.0, color="#334155", linespacing=1.28)

    # =========================================================================
    # STAGE 4: Horizon-Aware H-IDPP Acquisition & Wet-Lab Loop (Right)
    # =========================================================================
    _rounded_box(ax, 0.784, 0.14, 0.201, 0.73, fc="#F8FAFC", ec="#94A3B8", lw=1.3, radius=0.016)
    ax.text(0.8845, 0.842, "4. Horizon H-IDPP & DBTL", ha="center", va="center",
            fontsize=10.0, fontweight="bold", color="#0F4D92")
    ax.text(0.8845, 0.808, "Tiny Batches B = 8 x 8 Rounds", ha="center", va="center",
            fontsize=7.6, color="#475569")

    # Box 4a: Horizon Quality + Slot-0 Anchor
    _rounded_box(ax, 0.798, 0.57, 0.173, 0.205, fc="#EFF6FF", ec="#1D4ED8", lw=1.2, radius=0.012)
    ax.text(0.8845, 0.745, "Horizon Quality & Anchor", ha="center", va="center",
            fontsize=8.3, fontweight="bold", color="#1E40AF")
    ax.text(0.8845, 0.672, "beta_t: 2.0 -> 0.45 (round t/T)\ngamma_t: 0.22 -> 0.0\nSlot 0: argmax mu(x)",
            ha="center", va="center", fontsize=7.3, color="#1E3A8A", linespacing=1.32)
    ax.text(0.8845, 0.595, "Exploit peak without waste", ha="center", va="center",
            fontsize=6.9, style="italic", color="#1D4ED8")

    # Box 4b: Greedy MAP k-DPP
    _rounded_box(ax, 0.798, 0.36, 0.173, 0.18, fc="#F5F3FF", ec="#6D28D9", lw=1.2, radius=0.012)
    ax.text(0.8845, 0.510, "Posterior MAP k-DPP", ha="center", va="center",
            fontsize=8.3, fontweight="bold", color="#5B21B6")
    ax.text(0.8845, 0.435, "d2 = det C_{S+i} / det C_S\nmu + beta_t*sd*sqrt(d2)\n   + 0.5*gamma_t*log(d2)",
            ha="center", va="center", fontsize=7.1, color="#4C1D95", linespacing=1.32)
    ax.text(0.8845, 0.380, "Zero redundant clones in B=8", ha="center", va="center",
            fontsize=6.9, style="italic", color="#6D28D9")

    # Box 4c: Wet-Lab Assay Execution
    _rounded_box(ax, 0.798, 0.17, 0.173, 0.16, fc="#ECFDF5", ec="#059669", lw=1.3, radius=0.012)
    ax.text(0.8845, 0.298, "Low-Throughput Wet-Lab", ha="center", va="center",
            fontsize=8.3, fontweight="bold", color="#065F46")
    ax.text(0.8845, 0.228, "Assay B = 8 variants / round\n(HPLC / Kinetics / Fluorescence)\nReturns (y_r, round r)",
            ha="center", va="center", fontsize=7.2, color="#064E3B", linespacing=1.30)

    # =========================================================================
    # Connecting Forward Arrows & Closed-Loop Feedback Arrow
    # =========================================================================
    _arrow(ax, 0.240, 0.51, 0.268, 0.51, color="#0F4D92", lw=2.0)
    _arrow(ax, 0.500, 0.51, 0.528, 0.51, color="#B64342", lw=2.0)
    _arrow(ax, 0.756, 0.51, 0.784, 0.51, color="#6D28D9", lw=2.0)

    # Bottom closed-loop DBTL feedback bar
    ax.plot([0.8845, 0.8845], [0.17, 0.088], color="#059669", lw=2.0, zorder=4)
    ax.plot([0.8845, 0.642], [0.088, 0.088], color="#059669", lw=2.0, zorder=4)
    _arrow(ax, 0.642, 0.088, 0.642, 0.14, color="#059669", lw=2.0)
    ax.text(
        0.763,
        0.044,
        "Closed-Loop DBTL Feedback (t = 1 ... 8, total N = 72 <= 100)\nAppend (x_new, y_new, r = t) & Update ARD + Rank Posterior",
        ha="center",
        va="center",
        fontsize=7.6,
        fontweight="bold",
        color="#065F46",
        linespacing=1.35,
    )

    # Bottom-left key benchmark badge (strictly separated from feedback bar)
    _rounded_box(ax, 0.015, 0.018, 0.505, 0.088, fc="#F1F5F9", ec="#CBD5E1", lw=1.0, radius=0.010)
    ax.text(
        0.2675,
        0.062,
        "Evaluated across 10 Real Wet-Lab Protein Landscapes (629,825 variants: 7 SSMuLA + 3 ProteinGym)\n"
        "Head-to-head vs. TobitGE-BO (ESM-2 & Multimodal), StdGP-UCB, RankMLP, Boost/DNN-Ens & AdaLead",
        ha="center",
        va="center",
        fontsize=7.1,
        color="#334155",
        linespacing=1.38,
    )

    for ext in ("png", "pdf", "svg"):
        fig.savefig(out_dir / f"fig0_workflow_overview.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved workflow overview figure to {out_dir / 'fig0_workflow_overview.png'}")


if __name__ == "__main__":
    generate_workflow_figure()
