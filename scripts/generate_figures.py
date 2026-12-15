"""Generate all 8 publication-grade Nature/NMI-style figures (PNG + PDF + SVG, 300 DPI)
for StructRank-BO from verified benchmark CSV outputs.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_workflow_figure import generate_workflow_figure

# Mandatory Nature/NMI publication styling (editable vector text)
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 8.5,
    "axes.titlesize": 9.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.8,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.6,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.9,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

# Unified method color family across ALL figures
METHOD_COLORS: Dict[str, str] = {
    "StructRank-BO (Multimodal)": "#0F4D92",
    "StructRank-BO (Within-Round)": "#0D9488",
    "StructRank-BO (Geo+Seq)": "#3B82F6",
    "TobitGE-BO (Multimodal)": "#B64342",
    "TobitGE-BO (ESM-2)": "#E07A5F",
    "TobitGE-BO (Seq)": "#F2A694",
    "StdGP-UCB (Multimodal)": "#7C3AED",
    "StdGP-UCB (ESM-2)": "#A78BFA",
    "StdGP-UCB (Seq)": "#64748B",
    "LogGP-UCB": "#D97706",
    "RankMLP-UCB (Multimodal)": "#42949E",
    "DNN-Ens-TS": "#EC4899",
    "Boost-Ens-TS": "#84CC16",
    "AdaLead": "#2E7D32",
    "ProteinMPNN-ZeroShot": "#0891B2",
    "ESM2-ZeroShot": "#A16207",
    "Random": "#9CA3AF",
}


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(out_dir / f"{stem}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_dir / (stem + '.png')}", flush=True)


def _p_stars(p: float) -> str:
    if not np.isfinite(p):
        return ""
    if p < 1e-4:
        return "****"
    if p < 1e-3:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


# =============================================================================
# Fig 1: Empirical Sequence vs 3D Structure Modality Complementarity & Contacts
# =============================================================================
def fig1_modality_and_contacts(results_dir: Path, data_dir: Path, fig_dir: Path) -> None:
    df = pd.read_csv(results_dir / "multimodal_diagnostics" / "modality_zeroshot_summary.csv")
    order = ["avGFP", "AAV2", "Pab1", "GB1", "TrpB4", "TEV", "T7", "TrpB3A", "TrpB3C", "TrpB3D"]
    df["ord"] = df["dataset"].apply(lambda s: order.index(s) if s in order else 99)
    df = df.sort_values("ord").reset_index(drop=True)

    fig = plt.figure(figsize=(13.5, 5.2), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.65, 1.0, 1.05], wspace=0.30)

    # Panel A (Hero): Grouped bar comparing ESM-2 vs ProteinMPNN+Epi vs 3D Geo-Physics
    ax_a = fig.add_subplot(gs[0, 0])
    x = np.arange(len(df))
    w = 0.26
    ax_a.bar(x - w, df["rho_esm2"], width=w, color="#A16207", alpha=0.88, label="ESM-2 (650M, Sequence)")
    ax_a.bar(x, df["rho_mpnn_full"], width=w, color="#0F766E", alpha=0.92, label="ProteinMPNN+Epi (3D Structure)")
    ax_a.bar(x + w, df["rho_geo"], width=w, color="#3B82F6", alpha=0.85, label="3D Geo-Physics (Zero-GPU)")
    ax_a.axhline(0.0, color="#334155", lw=0.8)
    ax_a.axvline(2.5, color="#CBD5E1", lw=1.0, ls="--")
    ax_a.text(1.0, 0.78, "Full-Length DMS", ha="center", fontsize=7.5, color="#475569", fontweight="bold")
    ax_a.text(6.0, 0.44, "Combinatorial SSMuLA", ha="center", fontsize=7.5, color="#475569", fontweight="bold")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(df["dataset"], rotation=32, ha="right")
    ax_a.set_ylabel("Zero-Shot Spearman Correlation (rho)")
    ax_a.set_ylim(-0.15, 0.85)
    ax_a.set_title("A. Sequence vs. 3D Structure Complementarity (10 Benchmarks)")
    ax_a.legend(loc="upper right", fontsize=7.3)
    ax_a.grid(axis="y", alpha=0.25, ls=":")

    # Callout annotations on avGFP, Pab1, T7
    ax_a.annotate("3D 6.3x > Seq", xy=(0.0, 0.69), xytext=(0.45, 0.54),
                  arrowprops=dict(arrowstyle="->", color="#0F766E", lw=1.0),
                  fontsize=7.0, fontweight="bold", color="#0F766E")
    ax_a.annotate("Seq 2.3x > 3D", xy=(1.74, 0.69), xytext=(2.8, 0.59),
                  arrowprops=dict(arrowstyle="->", color="#A16207", lw=1.0),
                  fontsize=7.0, fontweight="bold", color="#A16207")
    ax_a.annotate("ESM-2 < 0\n(neg. transfer)", xy=(6.0 - w, -0.04), xytext=(5.7, -0.13),
                  fontsize=6.5, fontweight="bold", color="#B64342", ha="center")

    # Panel B: Top-32 enrichment parity scatter (ESM-2 vs ProteinMPNN)
    ax_b = fig.add_subplot(gs[0, 1])
    lim = 0.54
    ax_b.plot([0, lim], [0, lim], ls="--", color="#94A3B8", lw=1.1, zorder=1)
    ax_b.fill_between([0, lim], [0, lim], [lim, lim], color="#F0FDFA", alpha=0.55, zorder=0)
    ax_b.fill_between([0, lim], [0, 0], [0, lim], color="#FEFCE8", alpha=0.55, zorder=0)
    offsets = {
        "avGFP": (0.014, 0.008),
        "AAV2": (0.014, 0.010),
        "GB1": (-0.010, 0.022),
        "T7": (0.016, -0.008),
        "Pab1": (0.014, -0.010),
        "TrpB3C": (0.014, -0.024),
        "TrpB3A": (0.014, 0.010),
        "TEV": (0.014, 0.008),
        "TrpB3D": (0.010, -0.024),
        "TrpB4": (-0.032, 0.022),
    }
    for _, r in df.iterrows():
        c = "#0F766E" if r["top32_mpnn"] >= r["top32_esm2"] else "#A16207"
        ax_b.scatter(r["top32_esm2"], r["top32_mpnn"], s=58, color=c, edgecolor="white", lw=0.8, zorder=3)
        dx, dy = offsets.get(r["dataset"], (0.012, 0.010))
        ax_b.text(r["top32_esm2"] + dx, r["top32_mpnn"] + dy, r["dataset"], fontsize=7.2, color="#1E293B")
    ax_b.text(0.03, 0.48, "3D Structure Wins\n(avGFP, GB1, AAV2)", fontsize=7.2, color="#0F766E", fontweight="bold")
    ax_b.text(0.28, 0.03, "Sequence Wins\n(TrpB4, TEV, TrpB3D)", fontsize=7.2, color="#92400E", fontweight="bold")
    ax_b.set_xlim(-0.01, lim)
    ax_b.set_ylim(-0.01, lim)
    ax_b.set_xlabel("ESM-2 Top-32 Mean Fitness")
    ax_b.set_ylabel("ProteinMPNN+Epi Top-32 Mean Fitness")
    ax_b.set_title("B. Top-32 Enrichment Regime Split")

    # Panel C: Stacked 3D C_beta contact distance maps (GB1 vs TrpB4)
    gs_c = gs[0, 2].subgridspec(2, 1, hspace=0.45)
    for idx_p, (ds_name, labels) in enumerate([
        ("GB1", ["V39", "D40", "G41", "V54"]),
        ("TrpB4", ["V183", "F184", "V227", "S228"]),
    ]):
        ax_m = fig.add_subplot(gs_c[idx_p, 0])
        npz = np.load(data_dir / "cache" / f"{ds_name}_multimodal.npz")
        D = npz["contact_dist_matrix"]
        im = ax_m.imshow(D, cmap="YlGnBu_r", vmin=4.0, vmax=20.0)
        for i in range(D.shape[0]):
            for j in range(D.shape[1]):
                val = D[i, j]
                txt = "-" if i == j else f"{val:.1f}"
                col = "white" if (i == j or val < 10.5) else "#0F172A"
                ax_m.text(j, i, txt, ha="center", va="center", fontsize=7.2, color=col, fontweight="bold")
        ax_m.set_xticks(range(len(labels)))
        ax_m.set_xticklabels(labels, fontsize=7.4)
        ax_m.set_yticks(range(len(labels)))
        ax_m.set_yticklabels(labels, fontsize=7.4)
        ax_m.set_title(f"C{idx_p+1}. {ds_name} 3D C_beta Distances (A)", fontsize=8.5)
        cb = fig.colorbar(im, ax=ax_m, fraction=0.055, pad=0.04)
        cb.ax.tick_params(labelsize=6.8)

    _save_fig(fig, fig_dir, "fig1_modality_complementarity_and_3d")


# =============================================================================
# Fig 2: Suite 1 Combinatorial SSMuLA Multi-Round Trajectories (N = 8 -> 72)
# =============================================================================
def fig2_ssmu_trajectories(results_dir: Path, fig_dir: Path) -> None:
    df_traj = pd.read_csv(results_dir / "main_benchmark" / "trajectories.csv")
    datasets = ["GB1", "TrpB4", "TEV", "T7", "TrpB3A", "TrpB3C"]
    show_methods = [
        "StructRank-BO (Multimodal)",
        "StructRank-BO (Geo+Seq)",
        "TobitGE-BO (Multimodal)",
        "TobitGE-BO (ESM-2)",
        "StdGP-UCB (Multimodal)",
        "AdaLead",
        "Random",
    ]

    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.0), dpi=300)
    axes = axes.ravel()

    for ax, ds in zip(axes, datasets):
        sub = df_traj[df_traj["dataset"] == ds]
        for m in show_methods:
            m_df = sub[sub["method"] == m]
            if m_df.empty:
                continue
            grp = m_df.groupby("n_evals")["top10_mean"].agg(["mean", "sem"]).reset_index()
            is_hero = m == "StructRank-BO (Multimodal)"
            is_zero_gpu = m == "StructRank-BO (Geo+Seq)"
            lw = 2.4 if is_hero else (1.8 if is_zero_gpu else 1.35)
            ls = "--" if is_zero_gpu else ("-" if m != "Random" else ":")
            z = 5 if is_hero else (4 if is_zero_gpu else 2)
            col = METHOD_COLORS[m]
            ax.plot(grp["n_evals"], grp["mean"], color=col, lw=lw, ls=ls, label=m, zorder=z,
                    marker="o" if is_hero else None, markersize=3.4)
            ax.fill_between(
                grp["n_evals"],
                grp["mean"] - grp["sem"],
                grp["mean"] + grp["sem"],
                color=col,
                alpha=0.14 if is_hero else 0.06,
                zorder=z - 1,
            )
        ax.set_title(f"{ds} (Ultra-Low-N: 8 + 8x8 = 72)")
        ax.set_xlabel("Cumulative Wet-Lab Evaluations (N)")
        ax.set_ylabel("Top-10 Mean Fitness")
        ax.set_xticks([8, 24, 40, 56, 72])
        ax.grid(alpha=0.25, ls=":")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.02), fontsize=8.0)
    fig.suptitle(
        "Combinatorial SSMuLA Multi-Round Ultra-Low-N Discovery Trajectories (Mean +/- SEM, 10 Paired Seeds)",
        y=1.065, fontsize=11.0, fontweight="bold",
    )
    plt.tight_layout()
    _save_fig(fig, fig_dir, "fig2_ssmu_trajectories")


# =============================================================================
# Fig 3: Grand Unified 9-Protein Ultra-Low-N Benchmark Summary (1,440 Campaigns)
# =============================================================================
def fig3_grand_unified_summary(results_dir: Path, fig_dir: Path) -> None:
    df1 = pd.read_csv(results_dir / "main_benchmark" / "raw_runs.csv")
    df2 = pd.read_csv(results_dir / "proteingym_dms" / "dms_raw_runs.csv")
    df_all = pd.concat([df1, df2], ignore_index=True)

    from structrank_bo.benchmark.metrics import paired_wilcoxon_table

    w_t10 = paired_wilcoxon_table(df_all, "StructRank-BO (Multimodal)", metric="final_top10")
    agg = df_all.groupby("method", as_index=False)[["final_max", "final_top10", "auc_max", "hit_80", "top10_diversity"]].mean()
    agg = agg.merge(w_t10[["method", "wilcoxon_p"]], on="method", how="left").sort_values("final_top10", ascending=True)

    fig = plt.figure(figsize=(14.2, 6.2), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.0, 1.15], wspace=0.34)

    # Panel A: Horizontal ranked bar of Grand Top-10 across all 16 methods
    ax_a = fig.add_subplot(gs[0, 0])
    y_pos = np.arange(len(agg))
    colors = [METHOD_COLORS.get(m, "#64748B") for m in agg["method"]]
    bars = ax_a.barh(y_pos, agg["final_top10"], color=colors, alpha=0.90, height=0.72, edgecolor="white", lw=0.6)
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(agg["method"], fontsize=7.6)
    for i, (_, row) in enumerate(agg.iterrows()):
        st = "Ref." if row["method"] == "StructRank-BO (Multimodal)" else _p_stars(row["wilcoxon_p"])
        fw = "bold" if "StructRank-BO" in row["method"] else "normal"
        ax_a.text(row["final_top10"] + 0.005, i, f"{row['final_top10']:.3f} ({st})",
                  va="center", fontsize=7.0, fontweight=fw, color="#0F172A")
    ax_a.set_xlim(0.0, float(agg["final_top10"].max()) * 1.24)
    ax_a.set_xlabel("Grand Mean Top-10 Fitness (9 Proteins, N = 72)")
    ax_a.set_title("A. Grand Unified Top-10 Ranking (1,440 Campaigns)")
    ax_a.grid(axis="x", alpha=0.25, ls=":")

    # Panel B: Grand Max vs Hit >= 80% Pareto Frontier
    ax_b = fig.add_subplot(gs[0, 1])
    b_offsets = {
        "StructRank-BO (Multimodal)": (-92, 6),
        "StructRank-BO (Geo+Seq)": (-30, 12),
        "TobitGE-BO (ESM-2)": (-65, 16),
        "TobitGE-BO (Multimodal)": (-78, -17),
        "StdGP-UCB (Multimodal)": (-80, 8),
        "ProteinMPNN-ZeroShot": (-22, -20),
        "ESM2-ZeroShot": (7, -3),
        "AdaLead": (7, -3),
    }
    for _, row in agg.iterrows():
        m = row["method"]
        col = METHOD_COLORS.get(m, "#64748B")
        is_ours = "StructRank-BO" in m
        sz = 135 if m == "StructRank-BO (Multimodal)" else (95 if is_ours else 52)
        mk = "*" if m == "StructRank-BO (Multimodal)" else ("D" if is_ours else "o")
        ax_b.scatter(row["hit_80"] * 100.0, row["final_max"], s=sz, color=col, marker=mk,
                     edgecolor="white", lw=0.7, zorder=4 if is_ours else 2)
        if m in b_offsets:
            short = (
                m.replace("StructRank-BO", "StructRank")
                .replace("TobitGE-BO", "TobitGE")
                .replace("StdGP-UCB", "StdGP")
                .replace("ProteinMPNN-ZeroShot", "MPNN-ZS")
                .replace("ESM2-ZeroShot", "ESM2-ZS")
            )
            dx, dy = b_offsets[m]
            ax_b.annotate(
                short,
                xy=(row["hit_80"] * 100.0, row["final_max"]),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=6.8,
                fontweight="bold" if is_ours else "normal",
                color="#0F172A",
                arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.6) if abs(dx) > 15 else None,
            )
    ax_b.set_xlim(0.0, 42.0)
    ax_b.set_ylim(0.32, 0.69)
    ax_b.set_xlabel("80%-Optimum Hit Rate (%)")
    ax_b.set_ylabel("Grand Mean Best Fitness (Max)")
    ax_b.set_title("B. Discovery Peak vs. Reliability Frontier")
    ax_b.grid(alpha=0.25, ls=":")

    # Panel C: Per-Dataset Delta Top-10 Heatmap (StructRank-BO Multimodal minus key baselines)
    ax_c = fig.add_subplot(gs[0, 2])
    ds_order = ["GB1", "TrpB4", "TEV", "T7", "TrpB3A", "TrpB3C", "avGFP", "AAV2", "Pab1"]
    comp_methods = [
        ("TobitGE-BO (Multimodal)", "vs TobitGE\n(Multimodal)"),
        ("TobitGE-BO (ESM-2)", "vs TobitGE\n(ESM-2)"),
        ("StdGP-UCB (Multimodal)", "vs StdGP\n(Multimodal)"),
        ("AdaLead", "vs AdaLead"),
    ]
    piv = df_all.groupby(["dataset", "method"])["final_top10"].mean().unstack("method")
    mat = np.zeros((len(ds_order), len(comp_methods)))
    for i, ds in enumerate(ds_order):
        for j, (cm, _) in enumerate(comp_methods):
            mat[i, j] = piv.loc[ds, "StructRank-BO (Multimodal)"] - piv.loc[ds, cm]

    vmax = max(0.15, float(np.max(np.abs(mat))))
    im = ax_c.imshow(mat, cmap="RdYlGn", vmin=-vmax, vmax=vmax, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            col = "white" if abs(v) > 0.62 * vmax else "#0F172A"
            ax_c.text(j, i, f"{v:+.3f}", ha="center", va="center", fontsize=6.9, color=col, fontweight="bold")
    ax_c.set_xticks(range(len(comp_methods)))
    ax_c.set_xticklabels([lbl for _, lbl in comp_methods], fontsize=7.1)
    ax_c.set_yticks(range(len(ds_order)))
    ax_c.set_yticklabels(ds_order, fontsize=7.6)
    ax_c.set_title("C. StructRank-BO Top-10 Gain (+ = Win)")
    cb = fig.colorbar(im, ax=ax_c, fraction=0.05, pad=0.04)
    cb.ax.tick_params(labelsize=6.8)

    _save_fig(fig, fig_dir, "fig3_grand_unified_summary")


# =============================================================================
# Fig 4: Full-Length ProteinGym DMS Ultra-Low-N Benchmarks (avGFP, AAV2, Pab1)
# =============================================================================
def fig4_proteingym_dms(results_dir: Path, fig_dir: Path) -> None:
    df_traj = pd.read_csv(results_dir / "proteingym_dms" / "dms_trajectories.csv")
    df_raw = pd.read_csv(results_dir / "proteingym_dms" / "dms_raw_runs.csv")
    datasets = ["avGFP", "AAV2", "Pab1"]
    show_m = [
        "StructRank-BO (Multimodal)",
        "StructRank-BO (Geo+Seq)",
        "TobitGE-BO (Multimodal)",
        "TobitGE-BO (ESM-2)",
        "StdGP-UCB (Multimodal)",
        "AdaLead",
        "Random",
    ]

    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.0), dpi=300)
    for col_i, ds in enumerate(datasets):
        # Top row: trajectories
        ax = axes[0, col_i]
        sub = df_traj[df_traj["dataset"] == ds]
        for m in show_m:
            m_df = sub[sub["method"] == m]
            if m_df.empty:
                continue
            grp = m_df.groupby("n_evals")["top10_mean"].agg(["mean", "sem"]).reset_index()
            is_h = m == "StructRank-BO (Multimodal)"
            is_z = m == "StructRank-BO (Geo+Seq)"
            col = METHOD_COLORS[m]
            ax.plot(grp["n_evals"], grp["mean"], color=col,
                    lw=2.4 if is_h else (1.8 if is_z else 1.35),
                    ls="--" if is_z else ("-" if m != "Random" else ":"),
                    marker="o" if is_h else None, markersize=3.5, label=m, zorder=5 if is_h else 2)
            ax.fill_between(grp["n_evals"], grp["mean"] - grp["sem"], grp["mean"] + grp["sem"],
                            color=col, alpha=0.14 if is_h else 0.06)
        ax.set_title(f"{ds} Multi-Round Top-10 Trajectory")
        ax.set_xlabel("Wet-Lab Evaluations (N)")
        ax.set_ylabel("Top-10 Mean Fitness")
        ax.set_xticks([8, 24, 40, 56, 72])
        ax.grid(alpha=0.25, ls=":")

        # Bottom row: Final Max & Top-10 bars for key methods
        ax2 = axes[1, col_i]
        bar_m = [
            "StructRank-BO (Multimodal)",
            "StructRank-BO (Geo+Seq)",
            "TobitGE-BO (Multimodal)",
            "TobitGE-BO (ESM-2)",
            "StdGP-UCB (Multimodal)",
            "ProteinMPNN-ZeroShot",
            "ESM2-ZeroShot",
        ]
        sub_r = df_raw[(df_raw["dataset"] == ds) & (df_raw["method"].isin(bar_m))]
        g = sub_r.groupby("method")[["final_max", "final_top10"]].agg(["mean", "sem"])
        xs = np.arange(len(bar_m))
        w = 0.36
        max_vals = [g.loc[m, ("final_max", "mean")] for m in bar_m]
        max_sem = [g.loc[m, ("final_max", "sem")] for m in bar_m]
        t10_vals = [g.loc[m, ("final_top10", "mean")] for m in bar_m]
        t10_sem = [g.loc[m, ("final_top10", "sem")] for m in bar_m]
        bar_cols = [METHOD_COLORS[m] for m in bar_m]

        ax2.bar(xs - w / 2, max_vals, width=w, yerr=max_sem, color=bar_cols, alpha=0.92, capsize=2, label="Final Max")
        ax2.bar(xs + w / 2, t10_vals, width=w, yerr=t10_sem, color=bar_cols, alpha=0.48, edgecolor=bar_cols,
                lw=0.9, capsize=2, label="Top-10 Mean")
        short_lbls = [
            "StructRank\n(MM)", "StructRank\n(Geo+Seq)", "TobitGE\n(MM)",
            "TobitGE\n(ESM-2)", "StdGP\n(MM)", "MPNN\nZeroShot", "ESM-2\nZeroShot",
        ]
        ax2.set_xticks(xs)
        ax2.set_xticklabels(short_lbls, fontsize=6.7)
        ax2.set_ylabel("Fitness (Max solid / Top-10 shaded)")
        ax2.set_title(f"{ds} Final Ultra-Low-N Quality (N = 72)")
        ax2.set_ylim(0.0, 1.02)
        ax2.grid(axis="y", alpha=0.25, ls=":")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.02), fontsize=8.0)
    fig.suptitle(
        "Full-Length Multi-Mutant ProteinGym DMS Ultra-Low-N Benchmarks (L = 238-735 aa, 10 Paired Seeds)",
        y=1.06, fontsize=11.0, fontweight="bold",
    )
    plt.tight_layout()
    _save_fig(fig, fig_dir, "fig4_proteingym_fulllength")


# =============================================================================
# Fig 5: Multi-Round Wet-Lab Assay Stress Tests (4 Regimes, 1,280 Campaigns)
# =============================================================================
def fig5_wetlab_stress_tests(results_dir: Path, fig_dir: Path) -> None:
    df_reg = pd.read_csv(results_dir / "stress_tests" / "stress_by_regime.csv")
    df_sum = pd.read_csv(results_dir / "stress_tests" / "stress_summary.csv")

    regimes = [
        ("nonlinear_round_drift", "Nonlinear Round Drift\n(g_r(y) per round)"),
        ("lod_005_ceil_035", "LOD=0.05 +\nCeiling=0.35"),
        ("heavy_tail_outliers", "10% Outliers +\n15% Hetero. Noise"),
        ("wetlab_combined", "Combined Wet-Lab\nStress Regime"),
    ]
    focus_m = [
        "StructRank-BO (Multimodal)",
        "StructRank-BO (Within-Round)",
        "StructRank-BO (Geo+Seq)",
        "TobitGE-BO (Multimodal)",
        "TobitGE-BO (ESM-2)",
        "StdGP-UCB (Multimodal)",
        "LogGP-UCB",
        "RankMLP-UCB (Multimodal)",
    ]

    fig = plt.figure(figsize=(13.8, 5.2), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 1.0], wspace=0.28)

    # Panel A: Grouped bars across all 4 stress regimes
    ax_a = fig.add_subplot(gs[0, 0])
    x = np.arange(len(regimes))
    n_m = len(focus_m)
    w = 0.80 / n_m
    piv = df_reg.pivot(index="regime", columns="method", values="final_top10")
    for idx_m, m in enumerate(focus_m):
        if m not in piv.columns:
            continue
        vals = [piv.loc[rk, m] for rk, _ in regimes]
        offset = (idx_m - (n_m - 1) / 2.0) * w
        ax_a.bar(x + offset, vals, width=w * 0.92, color=METHOD_COLORS.get(m, "#64748B"),
                 alpha=0.92, label=m)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([rl for _, rl in regimes], fontsize=7.8)
    ax_a.set_ylabel("Mean Top-10 True Fitness (Hidden Oracle)")
    ax_a.set_title("A. Ultra-Low-N Discovery Under 4 Multi-Round Assay Corruptions")
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4, fontsize=7.1)
    ax_a.grid(axis="y", alpha=0.25, ls=":")

    # Panel B: Overall stress summary ranking with Wilcoxon p-value stars
    ax_b = fig.add_subplot(gs[0, 1])
    df_s = df_sum.sort_values("final_top10", ascending=True)
    yp = np.arange(len(df_s))
    ax_b.barh(yp, df_s["final_top10"], color=[METHOD_COLORS.get(m, "#64748B") for m in df_s["method"]],
              alpha=0.90, height=0.68)
    ax_b.set_yticks(yp)
    ax_b.set_yticklabels(df_s["method"], fontsize=7.4)
    for i, (_, row) in enumerate(df_s.iterrows()):
        st = "Ref." if row["method"] == "StructRank-BO (Multimodal)" else _p_stars(row["p_vs_ref_top10"])
        ax_b.text(row["final_top10"] + 0.005, i, f"{row['final_top10']:.3f} ({st})", va="center", fontsize=7.0)
    ax_b.set_xlim(0.0, float(df_s["final_top10"].max()) * 1.24)
    ax_b.set_xlabel("Overall Stress-Regime Mean Top-10 Fitness")
    ax_b.set_title("B. Aggregate Wet-Lab Stress Robustness (1,280 Campaigns)")
    ax_b.grid(axis="x", alpha=0.25, ls=":")

    _save_fig(fig, fig_dir, "fig5_wetlab_stress_tests")


# =============================================================================
# Fig 6: 9-Stage Ablation Staircase, ARD Modality Trajectories & 3D Epistasis
# =============================================================================
def fig6_ablations_and_mechanisms(results_dir: Path, data_dir: Path, fig_dir: Path) -> None:
    df_ab = pd.read_csv(results_dir / "ablations" / "ablation_summary.csv")
    df_ard = pd.read_csv(results_dir / "ablations" / "ard_trajectories.csv")
    df_off = pd.read_csv(results_dir / "ablations" / "offline_surrogate_summary.csv")

    fig = plt.figure(figsize=(14.4, 5.8), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.15, 0.95], wspace=0.32)

    # Panel A: 9-Stage Ablation Staircase
    ax_a = fig.add_subplot(gs[0, 0])
    yp = np.arange(len(df_ab))
    bar_cols = ["#94A3B8", "#64748B", "#475569", "#0D9488", "#3B82F6", "#A16207", "#0F766E", "#7C3AED", "#0F4D92"]
    ax_a.barh(yp, df_ab["final_top10"], color=bar_cols[: len(df_ab)], alpha=0.92, height=0.68)
    ax_a.set_yticks(yp)
    ax_a.set_yticklabels(df_ab["method"], fontsize=7.2)
    ax_a.invert_yaxis()
    for i, (_, r) in enumerate(df_ab.iterrows()):
        fw = "bold" if i == len(df_ab) - 1 else "normal"
        ax_a.text(r["final_top10"] + 0.004, i, f"{r['final_top10']:.3f} (Max {r['final_max']:.3f})",
                  va="center", fontsize=6.8, fontweight=fw)
    ax_a.set_xlim(0.0, float(df_ab["final_top10"].max()) * 1.38)
    ax_a.set_xlabel("Mean Top-10 Fitness (GB1, TrpB4, TEV, avGFP)")
    ax_a.set_title("A. 9-Stage Controlled Component & Modality Ablation")
    ax_a.grid(axis="x", alpha=0.25, ls=":")

    # Panel B: Learned ARD Effective Expert Weights (mu0 + tau) across 5 contrasting proteins
    ax_b = fig.add_subplot(gs[0, 1])
    ard_show = ["avGFP", "Pab1", "GB1", "TrpB4", "T7"]
    df_final_ard = df_ard[df_ard["round"] == df_ard["round"].max()]
    x = np.arange(len(ard_show))
    w = 0.26
    for idx_k, (keys, lbl, col) in enumerate([
        (["esm2"], "ESM-2 (Sequence)", "#A16207"),
        (["mpnn", "mpnn_epi", "mpnn_full"], "ProteinMPNN+Epi (3D)", "#0F766E"),
        (["geo"], "3D Geo-Physics", "#3B82F6"),
    ]):
        vals = []
        for ds in ard_show:
            sub = df_final_ard[df_final_ard["dataset"] == ds]
            total_w = 0.0
            for k in keys:
                m_col, t_col = f"mu0_{k}", f"tau_{k}"
                if m_col in sub.columns and not sub.empty:
                    total_w += float((sub[m_col].clip(lower=0.0) + sub[t_col]).mean())
            vals.append(total_w)
        ax_b.bar(x + (idx_k - 1) * w, vals, width=w, color=col, alpha=0.90, label=lbl)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(ard_show, fontsize=7.8)
    ax_b.set_ylabel("Learned ARD Modality Weight (mu0 + tau)")
    ax_b.set_title("B. Adaptive ARD Modality Arbitration (Round 8)")
    ax_b.legend(loc="upper left", fontsize=7.0)
    ax_b.grid(axis="y", alpha=0.25, ls=":")
    # Highlight exact zero on T7 ESM-2
    ax_b.annotate("ESM-2 = 0.000\n(shut off!)", xy=(4 - w, 0.02), xytext=(3.15, 0.72),
                  arrowprops=dict(arrowstyle="->", color="#B64342", lw=1.0),
                  fontsize=6.8, fontweight="bold", color="#B64342", ha="center")

    # Panel C: Learned 3D Contact-Graph Epistatic Edge Attribution vs Physical C_beta Distance
    ax_c = fig.add_subplot(gs[0, 2])
    edge_path = results_dir / "ablations" / "contact_edge_attributions.csv"
    if edge_path.exists():
        df_ed = pd.read_csv(edge_path)
        ds_meta = {
            "GB1": (["V39", "D40", "G41", "V54"], "#0F4D92", "o"),
            "TrpB4": (["V183", "F184", "V227", "S228"], "#0F766E", "s"),
        }
        for ds_name, (res_lbls, col, mk) in ds_meta.items():
            sub_e = df_ed[df_ed["dataset"] == ds_name].groupby(["site_p", "site_q"], as_index=False)["edge_weight"].mean()
            D = np.load(data_dir / "cache" / f"{ds_name}_multimodal.npz")["contact_dist_matrix"]
            dists = [float(D[int(r["site_p"]), int(r["site_q"])]) for _, r in sub_e.iterrows()]
            wts = sub_e["edge_weight"].values
            ax_c.scatter(dists, wts, s=62, color=col, marker=mk, alpha=0.90, edgecolor="white", lw=0.7, label=ds_name)
            # Annotate top learned epistatic hubs
            top_idx = int(np.argmax(wts))
            p_i = int(sub_e.iloc[top_idx]["site_p"])
            q_i = int(sub_e.iloc[top_idx]["site_q"])
            ax_c.annotate(
                f"{res_lbls[p_i]}-{res_lbls[q_i]}\n({dists[top_idx]:.1f} A)",
                xy=(dists[top_idx], wts[top_idx]),
                xytext=(8, -4),
                textcoords="offset points",
                fontsize=6.7,
                fontweight="bold",
                color=col,
            )
        # Overlay physical decay curve reference exp(-d^2 / 2*8.2^2)
        d_grid = np.linspace(4.2, 21.5, 100)
        ref_curve = 0.24 * np.exp(-0.5 * (d_grid / 8.2) ** 2)
        ax_c.plot(d_grid, ref_curve, ls="--", lw=1.2, color="#94A3B8", label="3D Contact Prior (s_d=8.2A)")
        ax_c.set_xlabel("Physical 3D C_beta-C_beta Distance (Angstrom)")
        ax_c.set_ylabel("Learned Epistatic Edge Weight")
        ax_c.set_title("C. 3D Contact-Graph Epistasis Attribution")
        ax_c.legend(loc="upper right", fontsize=6.7)
        ax_c.grid(alpha=0.25, ls=":")
    else:
        for m_tag, col, ls in [
            ("StructRank-BO (Multimodal)", "#0F4D92", "-"),
            ("StructRank-BO (Geo+Seq)", "#3B82F6", "--"),
        ]:
            sub = df_off[df_off["model"] == m_tag].sort_values("n_train")
            ax_c.plot(sub["n_train"], sub["ndcg_50"], marker="o", lw=2.0, ls=ls, color=col, label=m_tag)
        ax_c.set_xlabel("Offline Training Size (N)")
        ax_c.set_ylabel("Held-Out Pool NDCG@50")
        ax_c.set_title("C. Offline Ultra-Low-N Ranking Accuracy")
        ax_c.legend(loc="lower right", fontsize=6.9)
        ax_c.grid(alpha=0.25, ls=":")

    _save_fig(fig, fig_dir, "fig6_ablations_and_mechanisms")


# =============================================================================
# Fig 7: Ultra-Low-N Budget Sweep, Exact Monotonic Invariance & Newton Profile
# =============================================================================
def fig7_sensitivity_and_theory(results_dir: Path, fig_dir: Path) -> None:
    df_sw = pd.read_csv(results_dir / "sensitivity" / "budget_sweep_summary.csv")
    df_prof = pd.read_csv(results_dir / "sensitivity" / "complexity_newton_profile.csv")
    df_inv = pd.read_csv(results_dir / "sensitivity" / "monotonic_invariance_audit.csv")

    fig = plt.figure(figsize=(14.6, 4.9), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.0, 1.05], wspace=0.45)

    # Panel A: Ultra-Low-N Budget Sweep (N = 44 .. 96, <= 10 rounds)
    ax_a = fig.add_subplot(gs[0, 0])
    sched_order = df_sw[["schedule", "total_budget"]].drop_duplicates().sort_values("total_budget")
    x_pos = np.arange(len(sched_order))
    for m in [
        "StructRank-BO (Multimodal)",
        "StructRank-BO (Geo+Seq)",
        "TobitGE-BO (Multimodal)",
        "TobitGE-BO (ESM-2)",
        "StdGP-UCB (Multimodal)",
    ]:
        sub = df_sw[df_sw["method"] == m].set_index("schedule").reindex(sched_order["schedule"])
        is_h = m == "StructRank-BO (Multimodal)"
        ax_a.plot(
            x_pos, sub["final_top10"],
            marker="o", lw=2.3 if is_h else 1.5,
            ls="--" if m == "StructRank-BO (Geo+Seq)" else "-",
            color=METHOD_COLORS[m], label=m,
        )
    ax_a.set_xticks(x_pos)
    ax_a.set_xticklabels(sched_order["schedule"], rotation=20, ha="right", fontsize=7.2)
    ax_a.set_ylabel("Mean Top-10 Fitness (4 Flagship Proteins)")
    ax_a.set_title("A. Ultra-Low-N Budget & Round Schedule Sweep (N <= 96)")
    ax_a.legend(loc="lower right", fontsize=6.9)
    ax_a.grid(alpha=0.25, ls=":")

    # Panel B: Damped Newton Convergence & Runtime Scaling (149k pool)
    ax_b = fig.add_subplot(gs[0, 1])
    g = df_prof.groupby("n_train", as_index=False)[["newton_iters", "fit_seconds", "predict_149k_seconds"]].mean()
    ax_b.plot(g["n_train"], g["fit_seconds"], marker="s", lw=2.0, color="#0F4D92", label="Laplace + IFT Fit (s)")
    ax_b.plot(g["n_train"], g["predict_149k_seconds"], marker="^", lw=2.0, color="#0F766E", label="149k Pool Predict (s)")
    ax_b.set_xlabel("Training Sample Size (N <= 96)")
    ax_b.set_ylabel("Single-Core Wall Time (seconds)")
    ax_b.set_title("B. Ultra-Low-N Speed & Newton Convergence")
    ax_b.legend(loc="upper left", fontsize=7.0)
    ax_b.grid(alpha=0.25, ls=":")

    ax_b2 = ax_b.twinx()
    ax_b2.spines["right"].set_visible(True)
    ax_b2.spines["right"].set_color("#B64342")
    ax_b2.plot(g["n_train"], g["newton_iters"], marker="o", ls="--", lw=1.6, color="#B64342", label="Newton Iters")
    ax_b2.set_ylabel("Damped Newton Iterations", color="#B64342")
    ax_b2.tick_params(axis="y", colors="#B64342")
    ax_b2.set_ylim(0, max(12.0, float(g["newton_iters"].max()) + 3.0))

    # Panel C: Numerical Verification of Exact Monotonic Global-Epistasis Invariance
    ax_c = fig.add_subplot(gs[0, 2])
    df_nz = df_inv[df_inv["transform"] != "Identity (y)"].copy()
    # Floor at 1e-16 for clean log-scale plotting
    err_mu = np.maximum(df_nz["max_abs_mu_diff"].values, 1e-16)
    err_sd = np.maximum(df_nz["max_abs_sd_diff"].values, 1e-16)
    yi = np.arange(len(df_nz))
    ax_c.barh(yi - 0.18, err_mu, height=0.34, color="#0F4D92", alpha=0.90, label="Max |Delta mu*|")
    ax_c.barh(yi + 0.18, err_sd, height=0.34, color="#0D9488", alpha=0.85, label="Max |Delta sigma*|")
    ax_c.set_xscale("log")
    ax_c.set_xlim(1e-17, 1e-4)
    ax_c.axvline(1e-9, color="#B64342", ls="--", lw=1.1)
    ax_c.text(2.2e-9, 1.6, "1e-9\ntol", fontsize=7.0, color="#B64342", fontweight="bold", va="center")
    ax_c.set_yticks(yi)
    ax_c.set_yticklabels([t.split(" (")[0] for t in df_nz["transform"]], fontsize=7.5)
    ax_c.set_xlabel("Max Prediction Difference (Log Scale)")
    ax_c.set_title("C. Theorem 2 Monotonic Invariance Audit")
    ax_c.legend(loc="upper right", fontsize=6.9)
    ax_c.grid(axis="x", alpha=0.25, ls=":")

    _save_fig(fig, fig_dir, "fig7_sensitivity_and_theory")


def main() -> None:
    results_dir = Path("results")
    data_dir = Path("data")
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    print("[generate_figures] Generating all 8 publication-grade figures (PNG + PDF + SVG)...", flush=True)
    generate_workflow_figure(fig_dir)
    if (results_dir / "multimodal_diagnostics" / "modality_zeroshot_summary.csv").exists():
        fig1_modality_and_contacts(results_dir, data_dir, fig_dir)
    if (results_dir / "main_benchmark" / "trajectories.csv").exists():
        fig2_ssmu_trajectories(results_dir, fig_dir)
    if (results_dir / "main_benchmark" / "raw_runs.csv").exists() and (results_dir / "proteingym_dms" / "dms_raw_runs.csv").exists():
        fig3_grand_unified_summary(results_dir, fig_dir)
    if (results_dir / "proteingym_dms" / "dms_trajectories.csv").exists():
        fig4_proteingym_dms(results_dir, fig_dir)
    if (results_dir / "stress_tests" / "stress_by_regime.csv").exists():
        fig5_wetlab_stress_tests(results_dir, fig_dir)
    if (results_dir / "ablations" / "ablation_summary.csv").exists():
        fig6_ablations_and_mechanisms(results_dir, data_dir, fig_dir)
    if (results_dir / "sensitivity" / "budget_sweep_summary.csv").exists():
        fig7_sensitivity_and_theory(results_dir, fig_dir)
    print("[generate_figures] Done!")


if __name__ == "__main__":
    main()
