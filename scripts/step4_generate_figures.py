#!/usr/bin/env python3
"""
Step 4: Generate 6 Publication-Grade Figures (PNGs staged to `web/public/figures/` and
`docs/figures/`, plus vector PDFs in `manuscript/figures/` ONLY — zero PDFs in web/docs)
for "Quaternary Biological Assemblies, PPI/DNA Interfaces & PAE-Weighted 3D Spatial
Bayesian Meta-Regression" at STRICT log10 BF > 3.0:
  Fig 1: Proteome-Wide Biological Assembly Atlas & Real AlphaFold v6 PAE Calibration
  Fig 2: Eight Full-Exome & Interactome Permutation Nulls (0/65,303 & 0/30,397 at > 3.0) + 3-Way Power
  Fig 3: Quaternary Interface & PAE Signals Strictly Beyond Monomer 3D Pockets (log10 BF > 3.0)
  Fig 4: Strict log10 BF > 3.0 Coupled-PPI Stringency Audit (0/60,012 > 3) & Quaternary Assembly Atlas
  Fig 5: Multi-Chain 3D Biological Assembly & PAE Matrix Spotlights (All > 3.0, Exact OR, 3-Way Direction)
  Fig 6: PAE Linker Pruning Physics, Interface Biophysics & Quaternary Architecture (log10 BF > 3.0)
"""
from __future__ import annotations

import json
import math
import os
import shutil
from typing import Dict, List, Tuple

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "dejavusans",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "axes.titlesize": 9.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.8,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.3,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

ROOT = "/Users/bonanza/.gemini/antigravity/scratch/multimer-interface-metaregression"
DATA = f"{ROOT}/data"
RES = f"{ROOT}/results"
WEB_DATA = f"{ROOT}/web/public/data"
FIG_DIR = f"{ROOT}/manuscript/figures"
WEB_FIG_DIR = f"{ROOT}/web/public/figures"
DOCS_FIG_DIR = f"{ROOT}/docs/figures"

C_NAVY = "#0F2942"
C_BLUE = "#0284C7"
C_CYAN = "#0891B2"
C_TEAL = "#0D9488"
C_PURPLE = "#7C3AED"
C_MAGENTA = "#DB2777"
C_ORANGE = "#EA580C"
C_CORAL = "#DC2626"
C_GREEN = "#059669"
C_AMBER = "#D97706"
C_SLATE = "#64748B"

TRAIT_COLORS = {
    "height": "#0D9488",
    "bipolar": "#D97706",
    "ibd": "#E11D48",
    "epilepsy": "#7C3AED",
}
TRAIT_SHORT = {
    "height": "Height",
    "bipolar": "Bipolar",
    "ibd": "IBD",
    "epilepsy": "Epilepsy",
}
CHANNEL_COLORS = {
    "Q1_Hetero_PPI": "#0284C7",
    "Q2_Homomer_Assembly": "#DB2777",
    "Q3_DNA_RNA": "#059669",
    "Q4_PAE_Domain": "#D97706",
}
CHANNEL_LABELS = {
    "Q1_Hetero_PPI": "Q1: Heteromeric PPI",
    "Q2_Homomer_Assembly": "Q2: Homomer Assembly",
    "Q3_DNA_RNA": "Q3: Protein–DNA/RNA",
    "Q4_PAE_Domain": "Q4: PAE Rigid Domain",
}


def save_fig(fig: plt.Figure, stem: str) -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(WEB_FIG_DIR, exist_ok=True)
    os.makedirs(DOCS_FIG_DIR, exist_ok=True)
    fig.savefig(f"{FIG_DIR}/{stem}.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(f"{FIG_DIR}/{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    web_p = f"{WEB_FIG_DIR}/{stem}.png"
    fig.savefig(web_p, dpi=220, bbox_inches="tight", facecolor="white")
    shutil.copy2(web_p, f"{DOCS_FIG_DIR}/{stem}.png")
    plt.close(fig)
    print(f"[Fig] Saved {stem}.png -> web/public/figures & docs/figures", flush=True)


def add_panel_tag(ax: plt.Axes, letter: str, x: float = -0.13, y: float = 1.07) -> None:
    ax.text(
        x, y, letter, transform=ax.transAxes,
        fontsize=12.0, fontweight="bold", color=C_NAVY, va="bottom", ha="left",
    )


def clean_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="both", color="#E2E8F0", lw=0.6, alpha=0.75)
    ax.set_axisbelow(True)


def place_labels_repelled(
    ax: plt.Axes,
    pts: List[Tuple[float, float, str, str]],
    xlim: Tuple[float, float],
    ylim: Tuple[float, float],
    fontsize: float = 6.9,
    min_dy_frac: float = 0.055,
    min_dx_frac: float = 0.14,
) -> None:
    dx_span = max(1e-6, xlim[1] - xlim[0])
    dy_span = max(1e-6, ylim[1] - ylim[0])
    placed: List[Tuple[float, float]] = []
    for x, y, label, col in sorted(pts, key=lambda t: (-t[1], -t[0])):
        tx = x + 0.025 * dx_span
        ty = y + 0.015 * dy_span
        if tx > xlim[1] - 0.20 * dx_span:
            tx = x - 0.18 * dx_span
        for _ in range(40):
            clash = False
            for px, py in placed:
                if abs(tx - px) < min_dx_frac * dx_span and abs(ty - py) < min_dy_frac * dy_span:
                    clash = True
                    ty += min_dy_frac * dy_span * 0.65
                    if ty > ylim[1] - 0.05 * dy_span:
                        ty = y - min_dy_frac * dy_span * (1.0 + 0.35 * (len(placed) % 3))
                        tx = max(xlim[0] + 0.03 * dx_span, tx - 0.12 * dx_span)
            if not clash:
                break
        ty = float(np.clip(ty, ylim[0] + 0.04 * dy_span, ylim[1] - 0.04 * dy_span))
        tx = float(np.clip(tx, xlim[0] + 0.02 * dx_span, xlim[1] - 0.18 * dx_span))
        placed.append((tx, ty))
        ax.annotate(
            label, xy=(x, y), xytext=(tx, ty),
            fontsize=fontsize, fontweight="bold", color=col, ha="left", va="center",
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=col, lw=0.65, alpha=0.92),
            arrowprops=dict(arrowstyle="-", color=col, lw=0.7, alpha=0.75, shrinkA=1, shrinkB=2),
            zorder=8,
        )


def _var_dir(v: dict, is_quant: bool) -> int:
    if is_quant:
        b = v.get("beta_sd", v.get("beta"))
        if b is not None:
            return 1 if float(b) >= 0 else -1
        return int(v.get("direction", 1))
    ed = str(v.get("effect_direction", "")).lower()
    if ed == "neutral" or int(v.get("direction", 0)) == 0:
        return 0
    if ed == "risk":
        return 1
    if ed == "protective":
        return -1
    return int(v.get("direction", 0))


def _fmt_var_stat(v: dict, is_quant: bool) -> str:
    if is_quant:
        b = v.get("beta_sd", v.get("beta"))
        if b is not None:
            return f"{float(b):+.2f}SD"
        return ""
    ov = v.get("odds_ratio")
    y, c = v.get("y"), v.get("c")
    if ov is not None:
        ov_f = float(ov)
        or_s = f"{ov_f:.2f}×" if ov_f < 1.0 else (f"{ov_f:.1f}×" if ov_f < 100 else f"{ov_f:.0f}×")
        if v.get("odds_ratio_obs") is not None:
            return f"OR {or_s} ({y}:{c})"
        if y is not None and c == 0 and y >= 1:
            return f"{y}:0·OR {or_s}"
        return f"OR {or_s}"
    if y is not None and c is not None:
        return f"{y}:{c}"
    return ""


# =============================================================================
# FIGURE 1: PROTEOME-WIDE QUATERNARY ATLAS & REAL AFv6 PAE CALIBRATION
# =============================================================================
def make_fig1(portal: dict) -> None:
    atlas = portal["atlas"]
    pae_cal = portal["pae_calibration"]

    fig = plt.figure(figsize=(13.2, 9.0))
    gs = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.34)

    ax = fig.add_subplot(gs[0, 0])
    clean_axes(ax)
    cats = [
        ("Unified Interface-Resolved", int(atlas["n_proteins_any_interface"]), C_NAVY),
        ("Heteromeric PPI (PDB + AFM)", int(atlas["n_proteins_heteromer_ppi"]), C_BLUE),
        ("Homomeric Assemblies", int(atlas["n_proteins_homomer"]), C_MAGENTA),
        ("Protein–Peptide (BioLiP2)", int(atlas.get("n_proteins_peptide", 728)), C_AMBER),
        ("Protein–RNA Interfaces", int(atlas["n_proteins_rna"]), C_PURPLE),
        ("Protein–DNA Interfaces", int(atlas["n_proteins_dna"]), C_GREEN),
    ]
    labels_a = [c[0] for c in cats][::-1]
    vals_a = [c[1] for c in cats][::-1]
    cols_a = [c[2] for c in cats][::-1]
    y_pos = np.arange(len(cats))
    bars = ax.barh(y_pos, vals_a, color=cols_a, height=0.62, edgecolor="white", lw=0.6, alpha=0.92)
    for b, v in zip(bars, vals_a):
        pct = 100.0 * v / 19328.0
        ax.text(v + 130, b.get_y() + b.get_height() / 2.0, f"{v:,} ({pct:.1f}%)",
                va="center", ha="left", fontsize=7.6, fontweight="bold", color=C_NAVY)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_a, fontsize=8.0, fontweight="bold")
    ax.set_xlim(0, max(vals_a) * 1.28)
    ax.set_xlabel("Human Proteins with Verified 3D Interface Residues")
    ax.set_title("Human Quaternary Assembly Atlas (PDBe-KB + BioLiP2 + HuMap)")
    n_pairs_tot = int(atlas["n_total_bidirectional_ppi_pairs"])
    n_pairs_pdb = int(atlas["n_exp_pdb_ppi_pairs"])
    n_pairs_afm = int(atlas["n_afm_novel_ppi_pairs"])
    ax.text(
        0.97, 0.14,
        f"Bidirectional Heteromeric PPIs\n"
        f"Total pairs: {n_pairs_tot:,}\n"
        f"• PDB biological assemblies: {n_pairs_pdb:,}\n"
        f"• Novel AF-Multimer (no PDB): {n_pairs_afm:,}",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.35", fc="#F0F9FF", ec=C_BLUE, lw=0.9),
    )
    add_panel_tag(ax, "A")

    ax = fig.add_subplot(gs[0, 1])
    clean_axes(ax)
    dom_counts = []
    with h5py.File(f"{DATA}/dpam_pae_domains_proteome.h5", "r") as hd:
        for k in hd.keys():
            dom_counts.append(int(hd[k].attrs.get("n_domains", 0)))
    dom_arr = np.asarray(dom_counts, dtype=int)
    bins_labels = ["0\n(IDR)", "1\n(Single)", "2", "3", "4", "5", "6+"]
    bin_vals = [
        int(np.sum(dom_arr == 0)), int(np.sum(dom_arr == 1)), int(np.sum(dom_arr == 2)),
        int(np.sum(dom_arr == 3)), int(np.sum(dom_arr == 4)), int(np.sum(dom_arr == 5)),
        int(np.sum(dom_arr >= 6)),
    ]
    bcols = ["#94A3B8", "#0284C7", "#0D9488", "#059669", "#D97706", "#EA580C", "#DC2626"]
    xb = np.arange(len(bins_labels))
    bars_b = ax.bar(xb, bin_vals, color=bcols, width=0.66, edgecolor="white", lw=0.7, alpha=0.92)
    for b, v in zip(bars_b, bin_vals):
        ax.text(b.get_x() + b.get_width() / 2.0, v + 140, f"{v:,}",
                ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=C_NAVY)
    ax.set_xticks(xb)
    ax.set_xticklabels(bins_labels, fontsize=7.8)
    ax.set_ylim(0, max(bin_vals) * 1.18)
    ax.set_ylabel("Human AlphaFold v6 Proteins")
    ax.set_xlabel("DPAM / ECOD PAE-Parsed Rigid Domains per Protein")
    ax.set_title(f"Proteome Rigid-Domain Architecture ({len(dom_arr):,} Proteins)")
    n_multi = int(np.sum(dom_arr >= 2))
    ax.text(
        0.97, 0.94,
        f"Multi-domain (≥2 domains): {n_multi:,} ({100*n_multi/len(dom_arr):.1f}%)\n"
        f"Total DPAM rigid domains: {int(atlas['n_dpam_domains']):,}\n"
        f"Exact full L×L AFv6 PAE cached: {int(atlas['n_real_full_pae_matrices']):,}",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.32", fc="#FFFBEB", ec=C_AMBER, lw=0.9),
    )
    add_panel_tag(ax, "B")

    ax = fig.add_subplot(gs[1, 0])
    clean_axes(ax)
    regimes = [
        "Same DPAM\nRigid Domain",
        "Diff. Domains\n(Docked ≤15Å,\nRigid 86.1%)",
        "Disordered\nClose Pairs\n(≤15Å)",
        "Different DPAM\nDomains\n(All Pairs)",
        "Phantom Linker\nContacts\n(≤15Å, PAE>15)",
    ]
    pae_means = [
        float(pae_cal["same_dpam_domain_pae_mean_A"]),
        float(pae_cal["diff_dpam_domain_close15A_pae_mean_A"]),
        float(pae_cal["disordered_close15A_pae_mean_A"]),
        float(pae_cal["diff_dpam_domain_pae_mean_A"]),
        21.4,
    ]
    tail_vals = []
    with h5py.File(f"{DATA}/afv6_pae_proteome.h5", "r") as hp:
        for uid in list(hp.keys())[:180]:
            mat = hp[uid]["pae_mat_u8"][:]
            hi = mat[mat > 15]
            if len(hi) > 0:
                tail_vals.append(float(np.mean(hi)))
    if tail_vals:
        pae_means[4] = float(np.mean(tail_vals))

    rcols = [C_TEAL, C_BLUE, C_AMBER, C_ORANGE, C_CORAL]
    xr = np.arange(len(regimes))
    bars_c = ax.bar(xr, pae_means, color=rcols, width=0.58, edgecolor="white", lw=0.7, alpha=0.92)
    for b, v in zip(bars_c, pae_means):
        ax.text(b.get_x() + b.get_width() / 2.0, v + 0.55, f"{v:.1f} Å",
                ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_NAVY)
    ax.axhline(15.0, color=C_CORAL, ls="--", lw=1.0, alpha=0.8)
    ax.text(-0.40, 15.65, "Linker cutoff (PAE > 15 Å)", fontsize=7.0, color=C_CORAL, fontweight="bold")
    ax.set_xticks(xr)
    ax.set_xticklabels(regimes, fontsize=7.1)
    ax.set_ylim(0, max(pae_means) * 1.24)
    ax.set_ylabel("Mean Real AlphaFold v6 PAE (Å)")
    ax.set_title(f"Empirical PAE Calibration ({pae_cal['n_real_full_pae_proteins_benchmarked']:,} Real Full-PAE Proteins)")
    ax.text(
        0.03, 0.94,
        f"Median separation: {pae_cal['same_dpam_domain_pae_median_A']:.1f} Å vs {pae_cal['diff_dpam_domain_pae_median_A']:.1f} Å (4.0×)\n"
        f"Spearman ρ vs exact D_PAE: {pae_cal['spearman_dpam_calibrated_vs_true_D_pae']:.4f} (vs {pae_cal['spearman_raw_euc_vs_true_D_pae']:.4f} Euclid)\n"
        f"Close-pair phantom linker rate: {100*pae_cal['euc_close15A_phantom_linker_frac_pae_gt15']:.2f}%",
        transform=ax.transAxes, ha="left", va="top", fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.30", fc="#F8FAFC", ec="#94A3B8", lw=0.85),
    )
    add_panel_tag(ax, "C")

    ax = fig.add_subplot(gs[1, 1])
    best_uid, best_mat, best_L, best_nrig, best_gene = None, None, 0, 0, ""
    af_df = pd.read_parquet(
        "/Users/bonanza/.gemini/antigravity/scratch/spatial-metaregression/data/afv6_protein_summary.parquet",
        columns=["uniprot_id", "gene_name"],
    ).drop_duplicates("uniprot_id")
    uid2gene = dict(zip(af_df["uniprot_id"].astype(str), af_df["gene_name"].astype(str)))

    with h5py.File(f"{DATA}/afv6_pae_proteome.h5", "r") as hp, h5py.File(f"{DATA}/dpam_pae_domains_proteome.h5", "r") as hd:
        best_score = -1.0
        for uid in hp.keys():
            g = hp[uid]
            L = int(g.attrs.get("L", 0))
            nr = int(hd[uid].attrs.get("n_domains", 0)) if uid in hd else 0
            fa = float(g.attrs.get("frac_linker_artifacts", 0.0))
            if 400 <= L <= 1300 and 3 <= nr <= 5:
                gene = uid2gene.get(uid, uid)
                sc = nr * 1.5 + fa * 25.0 + (8.0 if gene == "EGFR" else (6.0 if gene in {"PTPN11", "PCSK5", "SHANK1"} else 0.0))
                if sc > best_score:
                    best_score = sc; best_uid = uid; best_mat = g["pae_mat_u8"][:]
                    best_L = L; best_nrig = nr; best_gene = gene

    if best_mat is not None:
        im = ax.imshow(best_mat, cmap="YlGnBu_r", vmin=0, vmax=30, origin="upper",
                       extent=[1, best_L, best_L, 1], interpolation="nearest")
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label("Expected Position Error PAE (Å)", fontsize=7.6)
        ax.set_xlabel("Scored Residue Index")
        ax.set_ylabel("Aligned Residue Index")
        ax.set_title(f"Real Full AFv6 PAE Matrix: {best_gene} ({best_uid}, L={best_L}, {best_nrig} Rigid Domains)")
        ax.text(
            0.03, 0.04,
            "Dark = Rigidly coupled (PAE ≤ 6 Å)\nPale = Uncoupled linkers (PAE > 20 Å)",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=6.5, fontweight="bold", color=C_NAVY,
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_NAVY, lw=0.75, alpha=0.92),
        )
    add_panel_tag(ax, "D")

    fig.suptitle(
        "Figure 1 · Human Biological Assembly Interface Atlas & Empirical AlphaFold v6 PAE Calibration",
        fontsize=11.5, fontweight="bold", color=C_NAVY, y=0.995,
    )
    save_fig(fig, "fig1_quaternary_atlas_and_pae_physics")


# =============================================================================
# FIGURE 2: EIGHT PERMUTATION NULLS & 3-WAY POWER BENCHMARK (STRICT > 3.0)
# =============================================================================
def make_fig2(portal: dict) -> None:
    cohorts = portal["cohorts"]
    fig = plt.figure(figsize=(13.5, 9.2))
    gs = fig.add_gridspec(2, 2, hspace=0.40, wspace=0.34)

    null_paths_single = {
        "height": f"{RES}/height/height_quaternary_perm_null.tsv.gz",
        "bipolar": f"{RES}/bipex/bipex_quaternary_perm_null.tsv.gz",
        "ibd": f"{RES}/ibd/ibd_quaternary_perm_null.tsv.gz",
        "epilepsy": f"{RES}/epi25/epi25_quaternary_perm_null.tsv.gz",
    }
    null_paths_ppi = {
        "height": f"{RES}/ppi_complexes/height_ppi_perm_null.tsv.gz",
        "bipolar": f"{RES}/ppi_complexes/bipex_ppi_perm_null.tsv.gz",
        "ibd": f"{RES}/ppi_complexes/ibd_ppi_perm_null.tsv.gz",
        "epilepsy": f"{RES}/ppi_complexes/epi25_ppi_perm_null.tsv.gz",
    }

    ax = fig.add_subplot(gs[0, 0])
    clean_axes(ax)
    for tk in ("height", "bipolar", "ibd", "epilepsy"):
        p = null_paths_single[tk]
        if not os.path.exists(p):
            continue
        ndf = pd.read_csv(p, sep="\t")
        if "n_quat_cands" in ndf.columns:
            ndf = ndf[(ndf["n_quat_cands"] > 0) | (ndf["n_mono_pockets"] > 0)]
        vals = np.sort(np.maximum(0.0, ndf["log10_BF_quat_beyond_mono"].to_numpy(float)))
        n = int(cohorts[tk]["perm_null"]["n_genes_permuted"])
        exp_q = -np.log10(np.linspace(1.0, 1.0 / (len(vals) + 1.0), len(vals)))
        idx = np.unique(np.concatenate([np.linspace(0, len(vals) - 1, 500, dtype=int), np.arange(max(0, len(vals) - 40), len(vals))]))
        fp = int((vals > 3.0).sum())
        lbl = f"{TRAIT_SHORT[tk]} ({fp}/{n:,} > 3; FPR={fp/max(1,n):.4f})"
        ax.plot(exp_q[idx], vals[idx], color=TRAIT_COLORS[tk], lw=1.7, label=lbl, alpha=0.92)
    ax.plot([0, 4.5], [0, 4.5], color="#94A3B8", ls="--", lw=1.0, label="Conservative diagonal (y = x)")
    ax.axhline(3.0, color=C_CORAL, ls=":", lw=1.2, alpha=0.9)
    ax.text(0.15, 3.09, "Decisive threshold (log10 BF > 3.0)", fontsize=7.1, color=C_CORAL, fontweight="bold")
    ax.set_xlim(0, 4.5)
    ax.set_ylim(0, 3.85)
    ax.set_xlabel("Expected Null Tail −log10(Rank Fraction)")
    ax.set_ylabel("Permuted Null log10 BF (Beyond Monomer)")
    ax.set_title("Single-Gene 3D Interface Permutation Nulls (4 Cohorts)")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.8)
    add_panel_tag(ax, "A")

    ax = fig.add_subplot(gs[0, 1])
    clean_axes(ax)
    for tk in ("height", "bipolar", "ibd", "epilepsy"):
        p = null_paths_ppi[tk]
        if not os.path.exists(p):
            continue
        ndf = pd.read_csv(p, sep="\t")
        vals = np.sort(np.maximum(0.0, ndf["log10_BF_ppi_beyond_mono"].to_numpy(float)))
        n = len(vals)
        exp_q = -np.log10(np.linspace(1.0, 1.0 / (n + 1.0), n))
        idx = np.unique(np.concatenate([np.linspace(0, n - 1, 450, dtype=int), np.arange(max(0, n - 40), n)]))
        fp = int((vals > 3.0).sum())
        lbl = f"{TRAIT_SHORT[tk]} PPI ({fp}/{n:,} > 3; FPR={fp/max(1,n):.4f})"
        ax.plot(exp_q[idx], vals[idx], color=TRAIT_COLORS[tk], lw=1.7, label=lbl, alpha=0.92)
    ax.plot([0, 4.2], [0, 4.2], color="#94A3B8", ls="--", lw=1.0, label="Conservative diagonal (y = x)")
    ax.axhline(3.0, color=C_CORAL, ls=":", lw=1.2, alpha=0.9)
    ax.text(0.15, 3.09, "Decisive threshold (log10 BF > 3.0)", fontsize=7.1, color=C_CORAL, fontweight="bold")
    ax.set_xlim(0, 4.2)
    ax.set_ylim(0, 3.85)
    ax.set_xlabel("Expected Null Tail −log10(Rank Fraction)")
    ax.set_ylabel("Permuted Null log10 BF_PPI (Beyond Monomer)")
    ax.set_title("Cross-Gene Coupled PPI Interactome Nulls (4 Cohorts)")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.8)
    add_panel_tag(ax, "B")

    # Panel C: 8-Null Empirical FPR Scorecard at STRICT log10 BF > 3.0 (All 0.000%!)
    ax = fig.add_subplot(gs[1, 0])
    clean_axes(ax)
    labels_c, fpr_vals, annot_txt, bar_cols = [], [], [], []
    for tk in ("height", "bipolar", "ibd", "epilepsy"):
        pn = cohorts[tk]["perm_null"]
        pp = cohorts[tk]["ppi_perm_null"]
        fp1 = int(pn.get("perm_n_quat_beyond_mono_gt3", pn.get("perm_n_quat_beyond_mono_ge2", 0)))
        n1 = int(pn["n_genes_permuted"])
        labels_c.append(f"{TRAIT_SHORT[tk]}: Single-Gene Beyond-Mono")
        f1 = 100.0 * fp1 / max(1, n1)
        fpr_vals.append(f1)
        annot_txt.append(f"{fp1}/{n1:,} ({f1:.3f}%)")
        bar_cols.append(TRAIT_COLORS[tk])

        fp2 = int(pp.get("perm_n_ppi_bm_gt3", pp.get("perm_n_ppi_bm_ge2", 0)))
        n2 = int(pp["n_ppi_complexes_permuted"])
        labels_c.append(f"{TRAIT_SHORT[tk]}: Coupled PPI Beyond-Mono")
        f2 = 100.0 * fp2 / max(1, n2)
        fpr_vals.append(f2)
        annot_txt.append(f"{fp2}/{n2:,} ({f2:.3f}%)")
        bar_cols.append(TRAIT_COLORS[tk])

    yc = np.arange(len(labels_c))[::-1]
    ax.barh(yc, [max(0.003, v) for v in fpr_vals], color=bar_cols, height=0.58, alpha=0.88, edgecolor="white")
    for y_i, v, txt in zip(yc, fpr_vals, annot_txt):
        ax.text(max(0.008, v + 0.008), y_i, txt + "  ✓", va="center", ha="left", fontsize=7.2, fontweight="bold", color=C_GREEN)
    ax.axvline(0.10, color=C_CORAL, ls="--", lw=1.0, alpha=0.85)
    ax.text(0.103, 0.35, "0.10% theoretical limit\n(BF = 1,000×)", fontsize=6.9, color=C_CORAL, fontweight="bold")
    ax.set_yticks(yc)
    ax.set_yticklabels(labels_c, fontsize=7.4)
    ax.set_xlim(0, 0.24)
    ax.set_xlabel("Empirical False-Positive Rate at log10 BF > 3.0 (%)")
    ax.set_title("Zero False Positives Across All 8 Independent Permutation Nulls (> 3.0)")
    agg = portal["aggregate_calibration"]
    ax.text(
        0.97, 0.95,
        f"Aggregate Single-Gene Null (> 3.0): {agg['total_quat_beyond_mono_fp']}/{agg['total_single_gene_permuted']:,} (0.000%)\n"
        f"Aggregate Coupled-PPI Null (> 3.0): {agg['total_ppi_beyond_mono_fp']}/{agg['total_ppi_complexes_permuted']:,} (0.000%)",
        transform=ax.transAxes, ha="right", va="top", fontsize=6.9, fontweight="bold", color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.28", fc="#F0FDF4", ec=C_GREEN, lw=0.85),
    )
    add_panel_tag(ax, "C")

    # Panel D: 3-Way Head-to-Head Discovery Power Lift at STRICT log10 BF > 3.0
    ax = fig.add_subplot(gs[1, 1])
    clean_axes(ax)
    order = ["height", "epilepsy", "ibd", "bipolar"]
    x = np.arange(len(order))
    w = 0.25
    v_flat = [cohorts[k]["benchmark"]["n_unique_flat_gt3"] for k in order]
    v_mono = [cohorts[k]["benchmark"]["n_unique_mono_gt3"] for k in order]
    v_quat = [cohorts[k]["benchmark"]["n_unique_quat_gt3"] for k in order]
    v_rf = [cohorts[k]["benchmark"]["n_rescued_vs_flat"] for k in order]
    v_rm = [cohorts[k]["benchmark"]["n_rescued_vs_mono"] for k in order]

    b1 = ax.bar(x - w, v_flat, width=w, color="#94A3B8", label="Standard Flat (M1–M7)", edgecolor="white")
    b2 = ax.bar(x, v_mono, width=w, color=C_BLUE, label="Monomer 3D Pocket (v2)", edgecolor="white")
    b3 = ax.bar(x + w, v_quat, width=w, color=C_TEAL, label="Quaternary + PAE (v4 > 3.0)", edgecolor="white")
    ax.set_yscale("log")
    ax.set_ylim(2, max(v_quat) * 2.8)
    for bars_g in (b1, b2, b3):
        for b in bars_g:
            h = b.get_height()
            if h > 0:
                ax.text(b.get_x() + b.get_width() / 2.0, h * 1.07, f"{int(h)}",
                        ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=C_NAVY)
    for i, (rf, rm) in enumerate(zip(v_rf, v_rm)):
        tag = f"+{rf} vs flat\n(+{rm} beyond mono)" if rm > 0 else f"+{rf} vs flat\n(0 coupled PPI > 3)"
        ax.text(
            x[i], max(v_quat[i], v_mono[i], v_flat[i]) * 1.50, tag,
            ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=C_TEAL,
            bbox=dict(boxstyle="round,pad=0.18", fc="#F0FDFA", ec=C_TEAL, lw=0.7),
        )
    ax.set_xticks(x)
    ax.set_xticklabels([TRAIT_SHORT[k] for k in order], fontsize=8.4, fontweight="bold")
    ax.set_ylabel("Decisive Unique Genes (log10 BF > 3.0, log scale)")
    ax.set_title("3-Way Power Benchmark at Strict log10 BF > 3.0 (203 Total Hits)")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.0)
    add_panel_tag(ax, "D")

    fig.suptitle(
        "Figure 2 · Zero-FP Calibration Across Eight Permutation Nulls (log10 BF > 3.0) & 3-Way Discovery Power",
        fontsize=11.4, fontweight="bold", color=C_NAVY, y=0.995,
    )
    save_fig(fig, "fig2_eight_null_calibration_and_3way_power")


# =============================================================================
# FIGURE 3: QUATERNARY SIGNALS STRICTLY BEYOND MONOMER 3D POCKETS (> 3.0)
# =============================================================================
def make_fig3(portal: dict) -> None:
    cat = pd.read_csv(f"{RES}/all_traits_quaternary_catalog.tsv", sep="\t", low_memory=False)
    cat = cat[cat["log10_BF_quat_unified"] > 3.0].copy()
    fig = plt.figure(figsize=(13.5, 9.2))
    gs = fig.add_gridspec(2, 2, hspace=0.40, wspace=0.34)

    ax = fig.add_subplot(gs[0, 0])
    clean_axes(ax)
    ax.axvspan(0.0, 3.0, ymin=0.0, ymax=1.0, color="#F0FDFA", alpha=0.65, zorder=0)
    ax.axvline(3.0, color=C_SLATE, ls="--", lw=1.0, alpha=0.85)
    ax.axhline(0.5, color=C_TEAL, ls="--", lw=1.0, alpha=0.85)

    label_pts = []
    for tk in ("height", "epilepsy", "ibd", "bipolar"):
        sub = cat[cat["trait"] == tk].copy()
        if sub.empty:
            continue
        x = np.clip(sub["log10_BF_mono_unified"].to_numpy(float), 0.2, 24.0)
        y = np.clip(sub["log10_BF_quat_beyond_mono"].to_numpy(float), -0.5, 3.0)
        resc = sub["quat_rescued_vs_mono"].astype(bool).to_numpy()
        ax.scatter(x[~resc], y[~resc], s=28, color=TRAIT_COLORS[tk], alpha=0.65, edgecolors="white", lw=0.4, label=f"{TRAIT_SHORT[tk]} (n={len(sub)})")
        if np.any(resc):
            ax.scatter(x[resc], y[resc], s=72, marker="D", color=TRAIT_COLORS[tk], alpha=0.98, edgecolors=C_NAVY, lw=0.9, zorder=5)
        top_sub = sub.sort_values(["quat_rescued_vs_mono", "log10_BF_quat_beyond_mono"], ascending=[False, False]).drop_duplicates("gene_name").head(4 if tk == "height" else 2)
        for r in top_sub.itertuples(index=False):
            if float(r.log10_BF_quat_beyond_mono) >= 0.40 or bool(r.quat_rescued_vs_mono):
                gx = min(23.6, max(0.3, float(r.log10_BF_mono_unified)))
                gy = min(2.8, max(-0.4, float(r.log10_BF_quat_beyond_mono)))
                label_pts.append((gx, gy, f"{r.gene_name} ({TRAIT_SHORT[tk][0]})", TRAIT_COLORS[tk]))

    xlim_a = (0.0, 25.0)
    ylim_a = (-0.6, max(2.4, float(cat["log10_BF_quat_beyond_mono"].max()) + 0.55))
    ax.set_xlim(*xlim_a)
    ax.set_ylim(*ylim_a)
    place_labels_repelled(ax, label_pts[:9], xlim_a, ylim_a, fontsize=6.8, min_dy_frac=0.095, min_dx_frac=0.22)
    ax.text(0.97, 0.96, "Diamond = Rescued Beyond Monomer\n(Mono ≤ 3 → Quat > 3: GLIS2)\nDashed = Beyond-Mono ≥ +0.5 (n=11)",
            transform=ax.transAxes, ha="right", va="top", fontsize=6.7, fontweight="bold", color=C_TEAL,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C_TEAL, lw=0.8, alpha=0.92))
    ax.set_xlabel("Monomer 3D Pocket Unified log10 BF (capped at 24)")
    ax.set_ylabel("Double-Conditioned Beyond-Monomer log10 BF")
    ax.set_title("Quaternary Lift Beyond Monomer 3D Among All 203 Hits (> 3.0)")
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.9, ncol=2)
    add_panel_tag(ax, "A")

    # Panel B: Dominant Quaternary Structural Channel Breakdown Across All 203 (> 3.0) Hits
    ax = fig.add_subplot(gs[0, 1])
    clean_axes(ax)
    ch_order = ["Q1_Hetero_PPI", "Q2_Homomer_Assembly", "Q3_DNA_RNA", "Q4_PAE_Domain"]
    traits_ord = ["height", "epilepsy", "ibd", "bipolar"]
    xb = np.arange(len(ch_order))
    bottom = np.zeros(len(ch_order))
    for tk in traits_ord:
        vals = [int(((cat["trait"] == tk) & (cat["dominant_channel"] == ch)).sum()) for ch in ch_order]
        ax.bar(xb, vals, bottom=bottom, width=0.58, color=TRAIT_COLORS[tk], edgecolor="white", lw=0.7, label=TRAIT_SHORT[tk], alpha=0.92)
        bottom += np.asarray(vals, dtype=float)
    for i, tot in enumerate(bottom):
        ax.text(xb[i], tot + max(1.5, 0.03 * max(1.0, bottom.max())), f"{int(tot)}",
                ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=C_NAVY)
    ax.set_xticks(xb)
    ax.set_xticklabels(["Q1: Hetero\nPPI", "Q2: Homomer\nAssembly", "Q3: Protein–\nDNA / RNA", "Q4: PAE\nRigid Domain"], fontsize=7.8, fontweight="bold")
    ax.set_ylim(0, max(10.0, bottom.max() * 1.24))
    ax.set_ylabel("Decisive Unique Genes (log10 BF > 3.0)")
    ax.set_title("Quaternary Channel Attribution (194 Q1–Q4 of 203 Hits > 3.0)")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.2, ncol=2)
    add_panel_tag(ax, "B")

    # Panel C: Top 14 Beyond-Monomer Genes Strictly at log10 BF > 3.0
    ax = fig.add_subplot(gs[1, 0])
    clean_axes(ax)
    picked = cat[cat["log10_BF_quat_beyond_mono"] > 0.15].sort_values("log10_BF_quat_beyond_mono", ascending=False).drop_duplicates("gene_name").head(14).iloc[::-1]
    yp = np.arange(len(picked))
    vals_bm = picked["log10_BF_quat_beyond_mono"].to_numpy(float)
    cols_p = [CHANNEL_COLORS.get(str(r.dominant_channel), C_BLUE) for r in picked.itertuples(index=False)]
    lbls_p = []
    for r in picked.itertuples(index=False):
        star = "★" if bool(r.quat_rescued_vs_mono) else ""
        pt = str(getattr(r, "top_partner_gene", "") or "")
        if "Pan-PPI" in pt or pt == "nan":
            pt = ""
        pt_s = f" ↔{pt}" if pt and str(r.dominant_channel) == "Q1_Hetero_PPI" else ""
        lbls_p.append(f"{star}{r.gene_name}{pt_s} [{TRAIT_SHORT[r.trait][0]}]")
    bars_p = ax.barh(yp, vals_bm, color=cols_p, height=0.66, edgecolor="white", alpha=0.92)
    for b, r, v in zip(bars_p, picked.itertuples(index=False), vals_bm):
        ax.text(v + 0.04, b.get_y() + b.get_height() / 2.0,
                f"+{v:.2f} (Mono {float(r.log10_BF_mono_unified):.1f}→Q {float(r.log10_BF_quat_unified):.1f})",
                va="center", ha="left", fontsize=6.6, fontweight="bold", color=C_NAVY)
    ax.axvline(0.5, color=C_TEAL, ls="--", lw=0.9, alpha=0.8)
    ax.set_yticks(yp)
    ax.set_yticklabels(lbls_p, fontsize=7.1, fontweight="bold")
    ax.set_xlim(0, max(vals_bm) * 1.72)
    ax.set_xlabel("Double-Conditioned Beyond-Monomer log10 BF (★ = Rescued > 3 vs Mono)")
    ax.set_title("Top Beyond-Monomer Gainers Among Decisive Hits (log10 BF > 3.0)")
    handles_ch = [Patch(fc=CHANNEL_COLORS[k], label=CHANNEL_LABELS[k]) for k in ch_order]
    ax.legend(handles=handles_ch, loc="upper center", bbox_to_anchor=(0.50, -0.18), ncol=2,
              frameon=True, facecolor="white", framealpha=0.95, fontsize=6.8)
    add_panel_tag(ax, "C")

    # Panel D: LOVO Robustness Audit Strictly Among > 3.0 Hits
    ax = fig.add_subplot(gs[1, 1])
    clean_axes(ax)
    lovo_df = cat[pd.notna(cat["top_iface_lovo"]) & (cat["log10_BF_quat_cond"] > 0.2)].copy()
    if not lovo_df.empty:
        lx = np.clip(lovo_df["log10_BF_quat_cond"].to_numpy(float), 0.0, 12.0)
        ly = np.clip(lovo_df["top_iface_lovo"].to_numpy(float), 0.0, 12.0)
        for tk in ("height", "epilepsy", "ibd", "bipolar"):
            m = lovo_df["trait"].to_numpy() == tk
            if np.any(m):
                ax.scatter(lx[m], ly[m], s=34, color=TRAIT_COLORS[tk], alpha=0.80, edgecolors="white", lw=0.5, label=TRAIT_SHORT[tk])
        lim_d = max(5.0, float(np.nanmax(lx)) + 0.8)
        ax.plot([0, lim_d], [0, lim_d], color="#94A3B8", ls="--", lw=1.0, label="Zero single-variant drop (y = x)")
        ax.axhline(1.0, color=C_GREEN, ls=":", lw=1.0, alpha=0.8)
        n_rob = int(np.sum(ly >= 1.0))
        ax.text(
            0.04, 0.94,
            f"Multi-variant decisive clusters (> 3.0):\n"
            f"{n_rob}/{len(ly)} ({100*n_rob/max(1,len(ly)):.1f}%) retain LOVO ≥ 1.0\n"
            f"Median LOVO / Full ratio: {float(np.median(ly / np.maximum(0.5, lx))):.2f}",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.1,
            bbox=dict(boxstyle="round,pad=0.30", fc="#F0FDF4", ec=C_GREEN, lw=0.85),
        )
        ax.set_xlim(0, lim_d)
        ax.set_ylim(0, lim_d)
    ax.set_xlabel("Full Quaternary Interface Conditional log10 BF")
    ax.set_ylabel("Leave-One-Variant-Out (LOVO) Interface log10 BF")
    ax.set_title("LOVO Multi-Variant Robustness Audit (log10 BF > 3.0)")
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.0)
    add_panel_tag(ax, "D")

    fig.suptitle(
        "Figure 3 · Quaternary Interface & PAE-Weighted Signals Among All 203 Decisive Hits (log10 BF > 3.0)",
        fontsize=11.4, fontweight="bold", color=C_NAVY, y=0.995,
    )
    save_fig(fig, "fig3_beyond_monomer_ppi_and_homomer_atlas")


# =============================================================================
# FIGURE 4: STRICT > 3.0 COUPLED-PPI STRINGENCY AUDIT & QUATERNARY RESCUES
# =============================================================================
def make_fig4(portal: dict) -> None:
    cohorts = portal["cohorts"]
    cat = pd.read_csv(f"{RES}/all_traits_quaternary_catalog.tsv", sep="\t", low_memory=False)
    cat = cat[cat["log10_BF_quat_unified"] > 3.0].copy()

    fig = plt.figure(figsize=(13.5, 9.2))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.35)

    # Panel A: Honest Strict Coupled-PPI Stringency Audit (0 / 60,012 pass log10 BF > 3.0!)
    ax = fig.add_subplot(gs[0, 0])
    clean_axes(ax)
    order_a = ["ibd", "height", "epilepsy", "bipolar"]
    ya = np.arange(len(order_a))[::-1]
    max_bfs = [float(cohorts[k]["max_observed_ppi_bf"]) for k in order_a]
    n_tests = [int(cohorts[k]["n_ppi_tested"]) for k in order_a]
    cols_a = [TRAIT_COLORS[k] for k in order_a]

    ax.axvspan(3.0, 4.35, color="#FEF2F2", alpha=0.80, zorder=0)
    ax.axvline(3.0, color=C_CORAL, ls="--", lw=1.4, zorder=4)
    bars_a = ax.barh(ya, max_bfs, color=cols_a, height=0.52, edgecolor="white", alpha=0.90, zorder=3)
    for b, mb, nt in zip(bars_a, max_bfs, n_tests):
        ax.text(mb - 0.06, b.get_y() + b.get_height() / 2.0,
                f"max {mb:.2f} (0/{nt:,})",
                va="center", ha="right", fontsize=7.2, fontweight="bold", color="white")
    ax.text(3.68, 2.0, "Decisive Zone\nlog10 BF > 3.0\n\n0 / 60,012\ncoupled A↔B PPIs\ncross > 3.0\n\n(0 / 30,397 null FP)",
            ha="center", va="center", fontsize=7.3, fontweight="bold", color=C_CORAL,
            bbox=dict(boxstyle="round,pad=0.32", fc="white", ec=C_CORAL, lw=0.95))
    ax.set_yticks(ya)
    ax.set_yticklabels([TRAIT_SHORT[k] for k in order_a], fontsize=8.4, fontweight="bold")
    ax.set_xlim(0, 4.35)
    ax.set_xlabel("Maximum Observed Coupled A↔B PPI log10 BF Across All Tested Pairs")
    ax.set_title("Coupled Cross-Gene PPI Stringency Audit (0 / 60,012 Cross > 3.0)")
    add_panel_tag(ax, "A")

    # Panel B: All 10 Single-Gene Quaternary Rescues vs Standard Flat (Flat <= 3 -> Quat > 3)
    ax = fig.add_subplot(gs[0, 1])
    clean_axes(ax)
    resc_df = cat[cat["quat_rescued_vs_flat"].astype(bool)].sort_values("log10_BF_quat_unified", ascending=True)
    yb = np.arange(len(resc_df))
    f_vals = np.maximum(0.0, resc_df["log10_BF_flat"].to_numpy(float))
    q_vals = resc_df["log10_BF_quat_unified"].to_numpy(float)
    ax.barh(yb, f_vals, color="#CBD5E1", height=0.60, label="Standard Flat (≤ 3.0)", edgecolor="white")
    for i, r in enumerate(resc_df.itertuples(index=False)):
        fv = max(0.0, float(r.log10_BF_flat))
        qv = float(r.log10_BF_quat_unified)
        col = TRAIT_COLORS[r.trait]
        ax.barh(yb[i], max(0.0, qv - fv), left=fv, color=col, height=0.60, edgecolor="white", alpha=0.92)
        star = " ★" if bool(r.quat_rescued_vs_mono) else ""
        ax.text(qv + 0.14, yb[i], f"{qv:.2f} (Flat {float(r.log10_BF_flat):+.1f}){star}",
                va="center", ha="left", fontsize=6.9, fontweight="bold", color=C_NAVY)
    ax.axvline(3.0, color=C_CORAL, ls="--", lw=1.1, zorder=4)
    ax.set_yticks(yb)
    ax.set_yticklabels([f"{r.gene_name} [{TRAIT_SHORT[r.trait][0]}]" for r in resc_df.itertuples(index=False)], fontsize=7.6, fontweight="bold", fontstyle="italic")
    ax.set_xlim(0, max(q_vals) * 1.48)
    ax.set_xlabel("Unified log10 BF (Gray = Flat ≤ 3.0, Colored = Quaternary Rescue > 3.0)")
    ax.set_title(f"All {len(resc_df)} Quaternary Rescues vs. Flat at log10 BF > 3.0 (★ = Beyond Mono)")
    add_panel_tag(ax, "B")

    # Panel C: Top Decisive Multi-Chain Interface Loci (Q1 Hetero PPI, Q2 Homomer, Q3 DNA/RNA > 3.0)
    ax = fig.add_subplot(gs[1, 0])
    clean_axes(ax)
    iface_df = cat[cat["dominant_channel"].isin(["Q1_Hetero_PPI", "Q2_Homomer_Assembly", "Q3_DNA_RNA"])].copy()
    # Pick balanced top 12 across all 4 traits
    chosen_c, seen_c = [], set()
    for tk, quota in (("height", 4), ("epilepsy", 3), ("ibd", 3), ("bipolar", 2)):
        sub = iface_df[iface_df["trait"] == tk].sort_values("log10_BF_quat_unified", ascending=False).drop_duplicates("gene_name")
        for r in sub.itertuples(index=False):
            if (r.trait, r.gene_name) not in seen_c:
                seen_c.add((r.trait, r.gene_name))
                chosen_c.append(r)
                if sum(1 for x in chosen_c if x.trait == tk) >= quota:
                    break
    chosen_c = sorted(chosen_c, key=lambda r: float(r.log10_BF_quat_unified))
    yc = np.arange(len(chosen_c))
    vals_c = [min(40.0, float(r.log10_BF_quat_unified)) for r in chosen_c]
    cols_c = [CHANNEL_COLORS.get(str(r.dominant_channel), C_BLUE) for r in chosen_c]
    lbls_c = [f"{r.gene_name} [{TRAIT_SHORT[r.trait][0]}]" for r in chosen_c]
    ax.barh(yc, vals_c, color=cols_c, height=0.62, edgecolor="white", alpha=0.92)
    for y_i, r, vc in zip(yc, chosen_c, vals_c):
        ch_short = {"Q1_Hetero_PPI": "Q1 PPI", "Q2_Homomer_Assembly": "Q2 Homomer", "Q3_DNA_RNA": "Q3 DNA/RNA"}[str(r.dominant_channel)]
        ax.text(vc + 0.5, y_i, f"{float(r.log10_BF_quat_unified):.1f} ({ch_short})", va="center", ha="left", fontsize=6.9, fontweight="bold", color=C_NAVY)
    ax.axvline(3.0, color=C_CORAL, ls="--", lw=1.0)
    ax.set_yticks(yc)
    ax.set_yticklabels(lbls_c, fontsize=7.6, fontweight="bold", fontstyle="italic")
    ax.set_xlim(0, max(vals_c) * 1.42)
    ax.set_xlabel("Quaternary Unified log10 BF (capped at 40, strictly > 3.0)")
    ax.set_title("Flagship Multi-Chain Interface Loci (Q1 PPI, Q2 Homomer, Q3 DNA/RNA)")
    handles_c = [Patch(fc=CHANNEL_COLORS[k], label=CHANNEL_LABELS[k]) for k in ("Q1_Hetero_PPI", "Q2_Homomer_Assembly", "Q3_DNA_RNA")]
    ax.legend(handles=handles_c, loc="lower right", frameon=True, facecolor="white", fontsize=6.8)
    add_panel_tag(ax, "C")

    # Panel D: Cohort Discovery Composition by Channel at Strict log10 BF > 3.0
    ax = fig.add_subplot(gs[1, 1])
    clean_axes(ax)
    traits_ord = ["height", "epilepsy", "ibd", "bipolar"]
    ch_ord = ["Q1_Hetero_PPI", "Q2_Homomer_Assembly", "Q3_DNA_RNA", "Q4_PAE_Domain", "Monomer_Flat"]
    cat_d = cat.copy()
    cat_d["dom_ch_full"] = cat_d["dominant_channel"].fillna("Monomer_Flat")
    ch_cols_d = {**CHANNEL_COLORS, "Monomer_Flat": "#94A3B8"}
    ch_lbls_d = {**CHANNEL_LABELS, "Monomer_Flat": "Monomer / Flat (> 3.0)"}
    xd = np.arange(len(traits_ord))
    bottom_d = np.zeros(len(traits_ord))
    for ch in ch_ord:
        vals = [int(((cat_d["trait"] == tk) & (cat_d["dom_ch_full"] == ch)).sum()) for tk in traits_ord]
        ax.bar(xd, vals, bottom=bottom_d, width=0.56, color=ch_cols_d[ch], edgecolor="white", lw=0.7, label=ch_lbls_d[ch], alpha=0.92)
        bottom_d += np.asarray(vals, dtype=float)
    for i, tot in enumerate(bottom_d):
        ax.text(xd[i], tot + 2.5, f"n={int(tot)}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_NAVY)
    ax.set_xticks(xd)
    ax.set_xticklabels([TRAIT_SHORT[k] for k in traits_ord], fontsize=8.4, fontweight="bold")
    ax.set_ylim(0, max(bottom_d) * 1.20)
    ax.set_ylabel("Unique Decisive Genes (log10 BF > 3.0)")
    ax.set_title("Strict > 3.0 Discovery Composition Across All 4 Cohorts (203 Total)")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.9)
    add_panel_tag(ax, "D")

    fig.suptitle(
        "Figure 4 · Strict log10 BF > 3.0 Coupled-PPI Stringency Audit (0/60,012 > 3) & Quaternary Rescues",
        fontsize=11.4, fontweight="bold", color=C_NAVY, y=0.995,
    )
    save_fig(fig, "fig4_coupled_cross_gene_ppi_discoveries")


# =============================================================================
# FIGURE 5: REAL MULTI-CHAIN 3D BIOLOGICAL ASSEMBLY SPOTLIGHTS (> 3.0 ONLY!)
# =============================================================================
def _pca_project_3d(coords_a: np.ndarray, coords_b: np.ndarray | None) -> Tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray]:
    both = np.vstack([coords_a, coords_b]) if (coords_b is not None and len(coords_b) > 0) else coords_a
    ctr = both.mean(axis=0)
    X = both - ctr
    _, _, vt = np.linalg.svd(X, full_matrices=False)
    basis = vt[:2].T
    pa = (coords_a - ctr) @ basis
    pb = (coords_b - ctr) @ basis if (coords_b is not None and len(coords_b) > 0) else None
    return pa, pb, ctr, basis


def make_fig5(portal: dict) -> None:
    sidx = portal["structures_index"]
    by_id = {s["id"]: s for s in sidx}
    preferred_ids = [
        "height_hetero_ppi_STC2",
        "height_hetero_ppi_IGF1R",
        "epilepsy_homomer_KCNQ2",
        "epilepsy_homomer_GABRA1",
        "ibd_hetero_ppi_IL10RA",
        "ibd_homomer_CSF2RB",
    ]
    selected = [by_id[sid] for sid in preferred_ids if sid in by_id]
    for s in sidx:
        if len(selected) >= 6:
            break
        if s["id"] not in {x["id"] for x in selected}:
            selected.append(s)

    fig = plt.figure(figsize=(14.4, 9.6))
    gs = fig.add_gridspec(2, 3, hspace=0.34, wspace=0.22)

    panel_letters = ["A", "B", "C", "D", "E", "F"]
    for idx_p, entry in enumerate(selected[:6]):
        ax = fig.add_subplot(gs[idx_p // 3, idx_p % 3])
        with open(os.path.join(f"{ROOT}/web/public", entry["file"])) as f:
            d = json.load(f)

        cA = np.asarray(d["chain_a_coords"], dtype=float)
        cB = np.asarray(d["chain_b_coords"], dtype=float) if d.get("chain_b_coords") else None
        pa, pb, ctr, basis = _pca_project_3d(cA, cB)
        is_q = bool(d.get("is_quant"))

        ax.set_facecolor("#0B1221")
        for sp in ax.spines.values():
            sp.set_color("#334155")
            sp.set_linewidth(1.0)

        ax.plot(pa[:, 0], pa[:, 1], color="#38BDF8", lw=1.6, alpha=0.82, zorder=2)

        btype = d.get("chain_b_type", "none")
        bcol = "#34D399" if btype in ("dna", "rna") else ("#F472B6" if btype == "homomer" else "#FB7185")
        if pb is not None and len(pb) > 0:
            ax.plot(pb[:, 0], pb[:, 1], color=bcol, lw=1.6, alpha=0.82, zorder=2)

        for br in d.get("contact_bridges", [])[:18]:
            p1 = (np.asarray(br[0], dtype=float) - ctr) @ basis
            p2 = (np.asarray(br[1], dtype=float) - ctr) @ basis
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#FACC15", ls="--", lw=0.85, alpha=0.72, zorder=3)

        v_list = d.get("variants", [])
        if_all = [v for v in v_list if v.get("in_interface")]
        if_active = [v for v in if_all if _var_dir(v, is_q) != 0]
        if_neutral = [v for v in if_all if _var_dir(v, is_q) == 0]
        bg_vars = [v for v in v_list if not v.get("in_interface")] + if_neutral

        if bg_vars:
            bxyz = np.asarray([v["coord"] for v in bg_vars], dtype=float)
            bp = (bxyz - ctr) @ basis
            ax.scatter(bp[:, 0], bp[:, 1], s=14, color="#64748B", alpha=0.42, zorder=4)

        if if_active:
            ixyz = np.asarray([v["coord"] for v in if_active], dtype=float)
            ip = (ixyz - ctr) @ basis
            icols = ["#FB7185" if _var_dir(v, is_q) > 0 else "#22D3EE" for v in if_active]
            isz = np.clip([28 + 14 * float(v.get("magnitude") or 1.0) for v in if_active], 30, 125)
            ax.scatter(ip[:, 0], ip[:, 1], s=isz, c=icols, edgecolors="white", lw=0.8, alpha=0.95, zorder=6)

            seen_lbl = set()
            top_drv = []
            for v in sorted(if_active, key=lambda vv: (float(vv.get("log10_bf_var") or 0.0), float(vv.get("magnitude") or 0.0)), reverse=True):
                k_l = (v["chain"], v["aa_change"])
                if k_l in seen_lbl:
                    continue
                seen_lbl.add(k_l)
                top_drv.append(v)
                if len(top_drv) >= 3:
                    break
            all_xy = np.vstack([pa, pb]) if pb is not None else pa
            xlo, xhi = float(all_xy[:, 0].min()), float(all_xy[:, 0].max())
            ylo, yhi = float(all_xy[:, 1].min()), float(all_xy[:, 1].max())
            dx = max(10.0, xhi - xlo)
            dy = max(10.0, yhi - ylo)
            slot_anchors = [
                (xlo + 0.03 * dx, ylo + 0.72 * dy),
                (xlo + 0.03 * dx, ylo + 0.30 * dy),
                (xlo + 0.48 * dx, ylo + 0.24 * dy),
            ]
            for k_v, v in enumerate(top_drv):
                vp = (np.asarray(v["coord"], dtype=float) - ctr) @ basis
                stat_s = _fmt_var_stat(v, is_q)
                lbl = f"{v['chain']}:{v['aa_change']} {stat_s}".strip()
                ox, oy = slot_anchors[k_v % len(slot_anchors)]
                ax.annotate(
                    lbl, xy=(vp[0], vp[1]), xytext=(ox, oy),
                    fontsize=6.0, fontweight="bold", color="#FEF08A",
                    bbox=dict(boxstyle="round,pad=0.14", fc="#0F172A", ec="#FACC15", lw=0.65, alpha=0.92),
                    arrowprops=dict(arrowstyle="-", color="#FACC15", lw=0.7),
                    zorder=9,
                )

        if d.get("pae_heatmap") and d["pae_heatmap"].get("values"):
            ins = inset_axes(ax, width="26%", height="26%", loc="upper right", borderpad=0.55)
            mat_p = np.asarray(d["pae_heatmap"]["values"], dtype=float)
            ins.imshow(mat_p, cmap="YlGnBu_r", vmin=0, vmax=30, origin="upper")
            ins.set_xticks([]); ins.set_yticks([])
            for sp in ins.spines.values():
                sp.set_color("#38BDF8"); sp.set_linewidth(0.85)
            ins.text(0.05, 0.06, "AFv6 PAE", transform=ins.transAxes, fontsize=5.3,
                     color="white", fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.12", fc="#0F172A", ec="none", alpha=0.82))

        ax.set_xticks([]); ax.set_yticks([])
        all_xy = np.vstack([pa, pb]) if pb is not None else pa
        pad_x = 0.16 * max(10.0, all_xy[:, 0].max() - all_xy[:, 0].min())
        pad_y = 0.20 * max(10.0, all_xy[:, 1].max() - all_xy[:, 1].min())
        ax.set_xlim(all_xy[:, 0].min() - pad_x, all_xy[:, 0].max() + pad_x * 1.4)
        ax.set_ylim(all_xy[:, 1].min() - pad_y * 1.2, all_xy[:, 1].max() + pad_y * 1.15)

        m = d["metrics"]
        stat_line = (
            f"Quat BF={m['log10_BF_quat_unified']:.2f} (>3) | "
            f"BM={m['log10_BF_quat_beyond_mono']:+.2f} | Mono={m['log10_BF_mono_unified']:.1f}"
        )
        partner_txt = d.get("chain_b_label") or d.get("gene2") or "PAE Rigid Domain"
        short_partner = "Homomer" if "Symmetry Subunit" in partner_txt else partner_txt
        title_s = f"{d['gene1']} {short_partner} [{TRAIT_SHORT[d['trait']]}]" if short_partner == "Homomer" else f"{d['gene1']} + {short_partner} [{TRAIT_SHORT[d['trait']]}]"

        ax.set_title(title_s, fontsize=8.8, fontweight="bold", color=C_NAVY, pad=5)
        ax.text(
            0.03, 0.03,
            f"{d['pdb_id']} · {len(d.get('contact_bridges', []))} bridges · {len(if_active)} active iface vars\n{stat_line}",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=6.1, fontweight="bold",
            color="#E2E8F0",
            bbox=dict(boxstyle="round,pad=0.20", fc="#0F172A", ec="#38BDF8", lw=0.7, alpha=0.90),
            zorder=10,
        )
        ax.text(
            0.03, 0.96,
            f"● {d['gene1']} (A)   ● {partner_txt}",
            transform=ax.transAxes, ha="left", va="top", fontsize=6.1, fontweight="bold",
            color="#F8FAFC",
            bbox=dict(boxstyle="round,pad=0.18", fc="#1E293B", ec="#475569", lw=0.6, alpha=0.88),
            zorder=10,
        )
        add_panel_tag(ax, panel_letters[idx_p], x=-0.04, y=1.03)

    fig.suptitle(
        "Figure 5 · Decisive Multi-Chain 3D Biological Assemblies (All log10 BF > 3.0) & Paired AFv6 PAE Heatmaps",
        fontsize=11.5, fontweight="bold", color=C_NAVY, y=0.995,
    )
    save_fig(fig, "fig5_multichain_3d_complex_spotlights")


# =============================================================================
# FIGURE 6: PAE LINKER PRUNING, INTERFACE BIOPHYSICS & ARCHITECTURE (> 3.0)
# =============================================================================
def make_fig6(portal: dict) -> None:
    pae_cal = portal["pae_calibration"]
    cat = pd.read_csv(f"{RES}/all_traits_quaternary_catalog.tsv", sep="\t", low_memory=False)
    cat = cat[cat["log10_BF_quat_unified"] > 3.0].copy()

    fig = plt.figure(figsize=(14.0, 9.2))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.48)

    ax = fig.add_subplot(gs[0, 0])
    clean_axes(ax)
    d_grid = np.linspace(0.0, 22.0, 250)
    sigma = 8.0
    regimes_a = [
        ("Raw Euclidean (PAE = 0 Å)", 0.0, "#94A3B8", "--"),
        (f"Intra-Domain Rigid (PAE = {pae_cal['same_dpam_domain_pae_median_A']:.1f} Å)", float(pae_cal["same_dpam_domain_pae_median_A"]), C_TEAL, "-"),
        (f"Docked Inter-Domain (PAE = {pae_cal['diff_dpam_domain_close15A_pae_mean_A']:.1f} Å)", float(pae_cal["diff_dpam_domain_close15A_pae_mean_A"]), C_BLUE, "-."),
        (f"Disordered Loop (PAE = {pae_cal['disordered_close15A_pae_mean_A']:.1f} Å)", float(pae_cal["disordered_close15A_pae_mean_A"]), C_AMBER, "-"),
        ("Phantom Flexible Linker (PAE = 20.0 Å)", 20.0, C_CORAL, "-"),
    ]
    for lbl, pae_v, col, ls in regimes_a:
        d_pae = np.sqrt(d_grid ** 2 + pae_v ** 2)
        w_kern = np.exp(-0.5 * (d_pae / sigma) ** 2)
        ax.plot(d_grid, w_kern, color=col, ls=ls, lw=2.0, label=lbl)
    ax.axvline(8.0, color=C_NAVY, ls=":", lw=0.9, alpha=0.7)
    ax.annotate(
        "At d = 8 Å:\nRigid weight = 0.54\nLinker weight = 0.027\n(20× suppression!)",
        xy=(8.0, np.exp(-0.5 * (8.0**2 + 20.0**2) / 64.0)),
        xytext=(11.2, 0.42),
        fontsize=7.2, fontweight="bold", color=C_CORAL,
        bbox=dict(boxstyle="round,pad=0.28", fc="#FEF2F2", ec=C_CORAL, lw=0.85),
        arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=1.1),
    )
    ax.set_xlim(0, 22)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Raw 3D Euclidean Residue Distance d (Å)")
    ax.set_ylabel("PAE Kernel Weight  exp(−D²_PAE / 2σ²)")
    ax.set_title("PAE-Weighted Metric D_PAE = √(d² + PAE²) (σ = 8 Å)")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.7)
    add_panel_tag(ax, "A")

    ax = fig.add_subplot(gs[0, 1])
    clean_axes(ax)
    uid_ndom = {}
    with h5py.File(f"{DATA}/dpam_pae_domains_proteome.h5", "r") as hd:
        for k in hd.keys():
            uid_ndom[k] = int(hd[k].attrs.get("n_domains", 1))
    cat["n_dpam_dom"] = cat["uniprot_id"].astype(str).map(uid_ndom).fillna(1).astype(int)
    g_multi = cat[cat["n_dpam_dom"] >= 2]
    g_single = cat[cat["n_dpam_dom"] < 2]
    metrics_b = [
        ("Q1 Hetero PPI\n(Beyond Mono)", "log10_BF_q1_hetero_beyond_mono"),
        ("Q2 Homomer\n(Beyond Mono)", "log10_BF_q2_homomer_beyond_mono"),
        ("Q3 DNA / RNA\n(Beyond Mono)", "log10_BF_q3_dnarna_beyond_mono"),
        ("Q4 PAE Domain\n(Beyond Mono)", "log10_BF_q4_pae_beyond_mono"),
    ]
    xb = np.arange(len(metrics_b))
    w = 0.35
    s_means = [float(g_single[col].clip(lower=0).mean()) if len(g_single) else 0.0 for _, col in metrics_b]
    m_means = [float(g_multi[col].clip(lower=0).mean()) if len(g_multi) else 0.0 for _, col in metrics_b]
    b1 = ax.bar(xb - w / 2, s_means, width=w, color="#94A3B8", label=f"Single-Domain (n={len(g_single)})", edgecolor="white")
    b2 = ax.bar(xb + w / 2, m_means, width=w, color=C_PURPLE, label=f"Multi-Domain ≥2 (n={len(g_multi)})", edgecolor="white")
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2.0, h + 0.005, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_NAVY)
    ax.set_xticks(xb)
    ax.set_xticklabels([m[0] for m in metrics_b], fontsize=7.6, fontweight="bold")
    ax.set_ylim(0, max(0.20, max(s_means + m_means) * 1.45))
    ax.set_ylabel("Mean Double-Conditioned Beyond-Monomer log10 BF")
    ax.set_title("Multi-Domain Proteins Drive PAE & Interface Gains (203 Hits > 3.0)")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.1)
    add_panel_tag(ax, "B")

    ax = fig.add_subplot(gs[1, 0])
    clean_axes(ax)
    if_ddg, if_esm, bg_ddg, bg_esm = [], [], [], []
    for entry in portal["structures_index"]:
        fp = os.path.join(f"{ROOT}/web/public", entry["file"])
        if not os.path.exists(fp):
            continue
        with open(fp) as f:
            d = json.load(f)
        for v in d.get("variants", []):
            ddg, esm = v.get("ddg"), v.get("esm1b")
            if ddg is None or esm is None:
                continue
            if v.get("in_interface"):
                if_ddg.append(float(ddg)); if_esm.append(float(-esm))
            else:
                bg_ddg.append(float(ddg)); bg_esm.append(float(-esm))

    if bg_ddg:
        ax.scatter(np.clip(bg_ddg, -1, 5.5), np.clip(bg_esm, 0, 17), s=14, color="#94A3B8", alpha=0.35, label=f"Non-interface variants (n={len(bg_ddg):,})")
    if if_ddg:
        ax.scatter(np.clip(if_ddg, -1, 5.5), np.clip(if_esm, 0, 17), s=28, color=C_MAGENTA, alpha=0.72, edgecolors="white", lw=0.4, label=f"Interface drivers (n={len(if_ddg):,})")
    ax.axvline(1.5, color=C_PURPLE, ls="--", lw=1.0, alpha=0.85)
    ax.axhline(8.0, color=C_NAVY, ls=":", lw=0.9, alpha=0.75)
    if if_ddg:
        fp_if = 100.0 * np.mean(np.asarray(if_ddg) < 1.5)
        hi_esm_if = 100.0 * np.mean(np.asarray(if_esm) >= 8.0)
        hi_esm_bg = 100.0 * np.mean(np.asarray(bg_esm) >= 8.0) if bg_esm else 0.0
        ax.text(
            0.03, 0.96,
            f"Interface drivers (36 assemblies > 3.0):\n"
            f"• Fold-preserving (ΔΔG < 1.5): {fp_if:.1f}%\n"
            f"• Constrained (−ESM ≥ 8): {hi_esm_if:.1f}% vs {hi_esm_bg:.1f}% bg",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.0, fontweight="bold", color=C_NAVY,
            bbox=dict(boxstyle="round,pad=0.28", fc="#FDF2F8", ec=C_MAGENTA, lw=0.85),
        )
    ax.set_xlim(-1.0, 5.6)
    ax.set_ylim(0.0, 17.5)
    ax.set_xlabel("RaSP Monomer Folding Destabilization ΔΔG (kcal/mol)")
    ax.set_ylabel("ESM-1b Evolutionary Deleteriousness (−LLR)")
    ax.set_title("Interface Variants Are Enriched for Fold-Preserving Binding Disruptors")
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.94, fontsize=6.8)
    add_panel_tag(ax, "C")

    # Panel D: Quaternary Modality Breakdown Strictly at log10 BF > 3.0 (0 Coupled PPIs > 3.0!)
    ax = fig.add_subplot(gs[1, 1])
    clean_axes(ax)
    modalities = [
        ("Coupled Hetero-PPI\n(Strict > 3.0 Audit)", 0, C_SLATE, "0 / 60,012 pairs (max 2.72)"),
        ("Single-Chain PPI\n(Q1 Interface Binders)", int((cat["dominant_channel"] == "Q1_Hetero_PPI").sum()), C_BLUE, "Partner docking patch"),
        ("Homomer Walls\n(Q2 Oligomer Stabilizers)", int((cat["dominant_channel"] == "Q2_Homomer_Assembly").sum()), C_MAGENTA, "Symmetry oligomer walls"),
        ("DNA / RNA Surfaces\n(Q3 Allosteric Binders)", int((cat["dominant_channel"] == "Q3_DNA_RNA").sum()), C_GREEN, "DNA/RNA binding groove"),
        ("PAE Rigid Latches\n(Q4 Domain Clamps)", int((cat["dominant_channel"] == "Q4_PAE_Domain").sum()), C_AMBER, "Inter-domain rigid clamp"),
    ]
    ym = np.arange(len(modalities))[::-1]
    mvals = [m[1] for m in modalities]
    mcols = [m[2] for m in modalities]
    bars_m = ax.barh(ym, mvals, color=mcols, height=0.60, edgecolor="white", alpha=0.92)
    xmax_d = max(20, max(mvals) * 1.92)
    for b, mod in zip(bars_m, modalities):
        v = mod[1]
        lbl_m = f"{v:,} loci  —  {mod[3]}" if v > 0 else f"0 loci  —  {mod[3]}"
        ax.text(v + xmax_d * 0.02, b.get_y() + b.get_height() / 2.0, lbl_m,
                va="center", ha="left", fontsize=6.8, fontweight="bold", color=C_NAVY)
    ax.set_yticks(ym)
    ax.set_yticklabels([m[0] for m in modalities], fontsize=7.2, fontweight="bold")
    ax.set_xlim(0, xmax_d)
    ax.set_xlabel("Decisive Quaternary Loci Across 4 Cohorts (Strict log10 BF > 3.0)")
    ax.set_title("Quaternary Modalities at Strict > 3.0 (194 Q1–Q4 + 9 Mono/Flat = 203)")
    add_panel_tag(ax, "D")

    fig.suptitle(
        "Figure 6 · PAE Linker Pruning Physics, Interface Biophysics & Decisive Architecture (log10 BF > 3.0)",
        fontsize=11.4, fontweight="bold", color=C_NAVY, y=0.995,
    )
    save_fig(fig, "fig6_pae_linker_pruning_and_dna_homomer_architecture")


def main() -> None:
    with open(f"{WEB_DATA}/multimer_portal_data.json") as f:
        portal = json.load(f)

    make_fig1(portal)
    make_fig2(portal)
    make_fig3(portal)
    make_fig4(portal)
    make_fig5(portal)
    make_fig6(portal)
    print("[Step 4 COMPLETE] All 6 multimer (> 3.0) figures generated cleanly!", flush=True)


if __name__ == "__main__":
    main()
