#!/usr/bin/env python3
"""
Step 2 & 3: Exome-Wide Quaternary Biological Assembly, PPI/DNA/RNA Interface & PAE-Weighted
3D Spatial Meta-Regression (`q-sBBMR` & `q-sBGMR-RE`) + Cross-Gene Coupled Two-Protein PPI
Interface Meta-Regression (`ppi-sBBMR` & `ppi-sBGMR-RE`) + Full-Exome & Full-Interactome
Permutation Null Verification across ALL 4 Landmark Sequencing Cohorts:

  1. Standing Height (Locke et al. 2026, N = 826,066 WES, AF <= 0.001)
  2. Bipolar Disorder (BipEx v2, 64,435 cases / 168,101 controls, AF <= 0.001)
  3. Inflammatory Bowel Disease (IBD, CD, UC, AF <= 0.001)
  4. Epilepsy (Epi25: EPI, DEE, GGE, NAFE, AF <= 0.001)

Strictly 3-way benchmarked on identical LD-pruned variants:
  Standard Non-Spatial Flat -> Monomer 3D Spatial (v2) -> Quaternary/Interface/PAE (v4)
plus coupled cross-chain PPI complexes!
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/bonanza/.gemini/antigravity/scratch/spatial-metaregression/src")
sys.path.insert(0, "/Users/bonanza/.gemini/antigravity/scratch/mechanistic-spatial-metaregression/scripts")
sys.path.insert(0, "/Users/bonanza/.gemini/antigravity/scratch/multimer-interface-metaregression/src")

from variant_3d_mapper import attach_atlas_residue_features, map_variants_to_af_h5
from spatial_metareg import load_pocket_cache
from step2_run_all_cohorts import (
    BIPEX_PARQUET,
    EPI_DIR,
    HEIGHT_PARQUET,
    IBD_DIR,
    SHM_EXCLUDED,
    load_bipex_portal,
    load_epi25_portal,
    load_height_portal,
    load_ibd_portal,
    load_ukb_r005_dropped_set,
)
from quaternary_atlas_loader import load_pae_and_cb_cache, load_unified_interface_catalog
from quaternary_spatial_engine import run_quaternary_sbbmr, run_quaternary_sbgmr_re
from ppi_complex_engine import run_ppi_complex_sbbmr, run_ppi_complex_sbgmr_re

ROOT = "/Users/bonanza/.gemini/antigravity/scratch/multimer-interface-metaregression"
RES_DIR = f"{ROOT}/results"
N_WORKERS = 10


def annotate_3way_flags(gdf: pd.DataFrame, portal_df: pd.DataFrame, join_cols: list[str]) -> pd.DataFrame:
    gdf = gdf.merge(portal_df, on=join_cols, how="left")
    gdf["portal_sig_2_5e6"] = gdf["portal_sig_2_5e6"].astype("boolean").fillna(False).astype(bool)
    gdf["missed_by_portal"] = ~gdf["portal_sig_2_5e6"]
    gdf["flat_detected"] = gdf["log10_BF_flat"] >= 2.0
    gdf["mono_detected"] = (
        (gdf["log10_BF_mono_unified"] >= 2.0)
        | (gdf["log10_BF_mono_spatial"] >= 2.0)
        | (gdf["log10_BF_mono_cond"] >= 2.0)
    )
    gdf["quat_detected"] = (
        (gdf["log10_BF_quat_unified"] >= 2.0)
        | (gdf["log10_BF_quat_spatial"] >= 2.0)
        | (gdf["log10_BF_quat_cond"] >= 2.0)
        | (gdf["log10_BF_quat_beyond_mono"] >= 2.0)
    )
    gdf["quat_rescued_vs_flat"] = (~gdf["flat_detected"]) & gdf["quat_detected"]
    gdf["quat_rescued_vs_mono"] = (~gdf["mono_detected"]) & gdf["quat_detected"]
    gdf["striking_beyond_mono"] = (
        (gdf["log10_BF_quat_beyond_mono"] >= 1.5)
        | (gdf["log10_BF_iface_beyond_mono"] >= 1.5)
        | (gdf["log10_BF_q1_hetero_beyond_mono"] >= 1.5)
        | (gdf["log10_BF_q2_homomer_beyond_mono"] >= 1.5)
        | (gdf["log10_BF_q3_dnarna_beyond_mono"] >= 1.5)
        | (gdf["log10_BF_q4_pae_beyond_mono"] >= 1.5)
    )
    return gdf


def summarize_q_perm(perm_df: pd.DataFrame, label: str) -> dict:
    p = perm_df[perm_df["n_quat_cands"] >= 1]
    n = max(1, len(p))
    p_if = perm_df[perm_df["has_hetero_ppi"] | perm_df["has_homomer"] | perm_df["has_dna_rna"]]
    n_if = max(1, len(p_if))
    out = {
        "cohort": label,
        "n_genes_permuted": int(len(p)),
        "n_genes_with_exp_or_afm_iface": int(len(p_if)),
        "perm_med_mono_cond": round(float(p["log10_BF_mono_cond"].median()), 4),
        "perm_med_quat_cond": round(float(p["log10_BF_quat_cond"].median()), 4),
        "perm_med_quat_beyond_mono": round(float(p["log10_BF_quat_beyond_mono"].median()), 4),
        "perm_p99_quat_cond": round(float(p["log10_BF_quat_cond"].quantile(0.99)), 4),
        "perm_p99_quat_beyond_mono": round(float(p["log10_BF_quat_beyond_mono"].quantile(0.99)), 4),
        "perm_max_quat_cond": round(float(p["log10_BF_quat_cond"].max()), 4),
        "perm_max_quat_beyond_mono": round(float(p["log10_BF_quat_beyond_mono"].max()), 4),
        "perm_n_mono_cond_ge2": int((p["log10_BF_mono_cond"] >= 2.0).sum()),
        "perm_n_quat_cond_ge2": int((p["log10_BF_quat_cond"] >= 2.0).sum()),
        "perm_n_quat_beyond_mono_ge2": int((p["log10_BF_quat_beyond_mono"] >= 2.0).sum()),
        "perm_n_iface_beyond_mono_ge2": int((p_if["log10_BF_iface_beyond_mono"] >= 2.0).sum()),
        "perm_fpr_mono_cond_ge2": round(float((p["log10_BF_mono_cond"] >= 2.0).sum()) / n, 6),
        "perm_fpr_quat_cond_ge2": round(float((p["log10_BF_quat_cond"] >= 2.0).sum()) / n, 6),
        "perm_fpr_quat_beyond_mono_ge2": round(float((p["log10_BF_quat_beyond_mono"] >= 2.0).sum()) / n, 6),
        "perm_fpr_iface_beyond_mono_ge2": round(float((p_if["log10_BF_iface_beyond_mono"] >= 2.0).sum()) / n_if, 6),
    }
    print(f"[Q-PERM {label}] {json.dumps(out)}", flush=True)
    return out


def summarize_ppi_perm(ppi_perm: pd.DataFrame, label: str) -> dict:
    n = max(1, len(ppi_perm))
    out = {
        "cohort": label,
        "n_ppi_complexes_permuted": int(len(ppi_perm)),
        "perm_med_ppi_cond_m7": round(float(ppi_perm["log10_BF_ppi_cond_m7"].median()), 4) if len(ppi_perm) else 0.0,
        "perm_p99_ppi_cond_m7": round(float(ppi_perm["log10_BF_ppi_cond_m7"].quantile(0.99)), 4) if len(ppi_perm) else 0.0,
        "perm_max_ppi_cond_m7": round(float(ppi_perm["log10_BF_ppi_cond_m7"].max()), 4) if len(ppi_perm) else 0.0,
        "perm_n_ppi_ge2": int((ppi_perm["log10_BF_ppi_cond_m7"] >= 2.0).sum()) if len(ppi_perm) else 0,
        "perm_n_ppi_bm_ge2": int((ppi_perm["log10_BF_ppi_beyond_mono"] >= 2.0).sum()) if len(ppi_perm) else 0,
        "perm_n_ppi_synergy_ge2": int(((ppi_perm["log10_BF_ppi_cond_m7"] >= 2.0) & (ppi_perm["delta_synergy_log10BF"] >= 0.3)).sum()) if len(ppi_perm) else 0,
        "perm_fpr_ppi_ge2": round(float((ppi_perm["log10_BF_ppi_cond_m7"] >= 2.0).sum()) / n, 6) if len(ppi_perm) else 0.0,
        "perm_fpr_ppi_bm_ge2": round(float((ppi_perm["log10_BF_ppi_beyond_mono"] >= 2.0).sum()) / n, 6) if len(ppi_perm) else 0.0,
    }
    print(f"[PPI-PERM {label}] {json.dumps(out)}", flush=True)
    return out


def compute_3way_benchmark(gdf: pd.DataFrame, trait_label: str) -> dict:
    # Deduplicate by gene_name keeping highest log10_BF_quat_unified (matching multi-group cohorts cleanly)
    best = gdf.sort_values("log10_BF_quat_unified", ascending=False).drop_duplicates("gene_name")
    n_flat = int(best["flat_detected"].sum())
    n_mono = int(best["mono_detected"].sum())
    n_quat = int(best["quat_detected"].sum())
    n_resc_flat = int(best["quat_rescued_vs_flat"].sum())
    n_resc_mono = int(best["quat_rescued_vs_mono"].sum())
    n_strike_bm = int(best["striking_beyond_mono"].sum())
    n_q1_bm = int((best["log10_BF_q1_hetero_beyond_mono"] >= 1.5).sum())
    n_q2_bm = int((best["log10_BF_q2_homomer_beyond_mono"] >= 1.5).sum())
    n_q3_bm = int((best["log10_BF_q3_dnarna_beyond_mono"] >= 1.5).sum())
    n_q4_bm = int((best["log10_BF_q4_pae_beyond_mono"] >= 1.5).sum())
    out = {
        "trait": trait_label,
        "n_unique_genes_tested": int(len(best)),
        "n_unique_flat_ge2": n_flat,
        "n_unique_mono_ge2": n_mono,
        "n_unique_quat_ge2": n_quat,
        "n_rescued_vs_flat": n_resc_flat,
        "n_rescued_vs_mono": n_resc_mono,
        "n_striking_beyond_mono_ge1_5": n_strike_bm,
        "n_q1_hetero_beyond_mono": n_q1_bm,
        "n_q2_homomer_beyond_mono": n_q2_bm,
        "n_q3_dnarna_beyond_mono": n_q3_bm,
        "n_q4_pae_beyond_mono": n_q4_bm,
        "rescued_vs_mono_genes": best[best["quat_rescued_vs_mono"]].sort_values("log10_BF_quat_unified", ascending=False)["gene_name"].head(20).tolist(),
        "top_beyond_mono_genes": best[best["striking_beyond_mono"]].sort_values("log10_BF_quat_beyond_mono", ascending=False)["gene_name"].head(20).tolist(),
    }
    print(f"[3-WAY BENCHMARK {trait_label}] {json.dumps(out)}", flush=True)
    return out


def load_ibd_mapped(dropped_ld: set) -> pd.DataFrame:
    ibd_cols = [
        "consequence", "gene_id", "gene_name", "group", "variantID", "chr", "pos", "ref", "alt",
        "ac_case", "an_case", "ac_ctrl", "an_ctrl", "af_pooled",
        "prob_0", "am_pathogenicity", "beta_hybrid", "var_hybrid", "used_firth_fallback",
    ]
    df_raw = pd.read_parquet(
        f"{IBD_DIR}/data/ibd_merged_variants.parquet",
        columns=ibd_cols,
        filters=[("af_pooled", "<=", 0.001)],
    )
    for c in ["variantID", "group", "consequence", "gene_id", "gene_name", "chr", "ref", "alt"]:
        if hasattr(df_raw[c], "cat"):
            df_raw[c] = df_raw[c].astype(str)
    qc = pd.read_parquet(
        f"{IBD_DIR}/data/qc_summary_statistics/ibd_variant_qc_matched.parquet",
        columns=["variantID", "analysis_group", "filter", "filtered_by"],
    )
    qc["group"] = qc["analysis_group"].map({"cd-control": "CD", "uc-control": "UC", "ibd-control": "IBD"})
    qc = qc.drop_duplicates(["variantID", "group"])
    merged_qc = pd.merge(df_raw, qc[["variantID", "group", "filter", "filtered_by"]], on=["variantID", "group"], how="left")
    del df_raw, qc
    df_ibd = merged_qc[
        merged_qc["filtered_by"].isna()
        & (~merged_qc["filter"].isin(["hard-failed", "soft-failed"]))
        & (~merged_qc["consequence"].isin(["synonymous_variant", "splice_region_variant"]))
        & (~merged_qc["gene_name"].isin(SHM_EXCLUDED))
    ].drop(columns=["filter", "filtered_by"]).copy()
    del merged_qc
    df_ibd = df_ibd[~df_ibd["variantID"].isin(dropped_ld)].copy()
    m_ibd = attach_atlas_residue_features(map_variants_to_af_h5(df_ibd))
    return df_ibd.merge(m_ibd, on=["chr", "pos", "ref", "alt"], how="left")


def load_epi25_mapped(dropped_ld: set) -> pd.DataFrame:
    epi_cols = [
        "consequence", "gene_id", "gene_name", "group", "variantID", "chr", "pos", "ref", "alt",
        "ac_case", "an_case", "ac_ctrl", "an_ctrl", "af_pooled",
        "prob_0", "am_pathogenicity", "beta_hybrid", "var_hybrid", "used_firth_fallback",
    ]
    df_epi = pd.read_parquet(
        f"{EPI_DIR}/data/epi25_merged_variants.parquet",
        columns=epi_cols,
        filters=[("af_pooled", "<=", 0.001)],
    )
    for c in ["variantID", "group", "consequence", "gene_id", "gene_name", "chr", "ref", "alt"]:
        if hasattr(df_epi[c], "cat"):
            df_epi[c] = df_epi[c].astype(str)
    df_epi = df_epi[(df_epi["consequence"] != "synonymous") & (~df_epi["gene_name"].isin(SHM_EXCLUDED))].copy()
    df_epi = df_epi[~df_epi["variantID"].isin(dropped_ld)].copy()
    m_epi = attach_atlas_residue_features(map_variants_to_af_h5(df_epi))
    return df_epi.merge(m_epi, on=["chr", "pos", "ref", "alt"], how="left")


def main():
    t0 = time.time()
    for d in ("height", "bipex", "ibd", "epi25", "ppi_complexes"):
        os.makedirs(f"{RES_DIR}/{d}", exist_ok=True)

    per_prot_ifaces, ppi_pairs, cat_summary = load_unified_interface_catalog()
    pae_cache = load_pae_and_cb_cache()
    pocket_cache = load_pocket_cache()

    master = {"catalog_summary": cat_summary, "cohorts": {}, "ppi_complexes": {}}

    # =========================================================================
    # 1. STANDING HEIGHT (N = 826,066 WES) — q-sBGMR-RE + ppi-sBGMR-RE + NULLS
    # =========================================================================
    h_done = f"{RES_DIR}/height/height_q_summary.json"
    if os.path.exists(h_done):
        print("\n[1/4 STANDING HEIGHT] Loaded cached results.", flush=True)
        with open(h_done) as f:
            master["cohorts"]["height"] = json.load(f)
    else:
        print("\n================ [1/4 STANDING HEIGHT] q-sBGMR-RE & ppi-sBGMR-RE ================", flush=True)
        df_h = pd.read_parquet(HEIGHT_PARQUET)
        for c in ["gene_id", "gene_name", "consequence", "chr", "ref", "alt"]:
            if c in df_h.columns and hasattr(df_h[c], "cat"):
                df_h[c] = df_h[c].astype(str)
        df_h = df_h[~df_h["gene_name"].isin(SHM_EXCLUDED)].copy()
        m_h = attach_atlas_residue_features(map_variants_to_af_h5(df_h))
        df_h = df_h.merge(m_h, on=["chr", "pos", "ref", "alt"], how="left")
        del m_h; gc.collect()

        g_h, if_h, cal_h = run_quaternary_sbgmr_re(df_h, per_prot_ifaces, pae_cache, pocket_cache=pocket_cache, n_workers=N_WORKERS, permute_3d=False)
        g_h = annotate_3way_flags(g_h, load_height_portal(), ["gene_id"])
        g_h.to_csv(f"{RES_DIR}/height/height_quaternary_genes.tsv.gz", sep="\t", index=False, compression="gzip")
        if_h.to_csv(f"{RES_DIR}/height/height_quaternary_ifaces.tsv.gz", sep="\t", index=False, compression="gzip")

        g_hp, _, _ = run_quaternary_sbgmr_re(df_h, per_prot_ifaces, pae_cache, pocket_cache=pocket_cache, n_workers=N_WORKERS, permute_3d=True, perm_seed=77)
        g_hp.to_csv(f"{RES_DIR}/height/height_quaternary_perm_null.tsv.gz", sep="\t", index=False, compression="gzip")
        hp_sum = summarize_q_perm(g_hp, "Standing_Height")
        h_bench = compute_3way_benchmark(g_h, "Standing_Height")

        # Coupled cross-gene PPI complexes + permutation null
        ppi_h = run_ppi_complex_sbgmr_re(df_h, ppi_pairs, pae_cache, pocket_cache, permute_iface=False)
        ppi_h.to_csv(f"{RES_DIR}/ppi_complexes/height_ppi_complexes.tsv.gz", sep="\t", index=False, compression="gzip")
        ppi_hp = run_ppi_complex_sbgmr_re(df_h, ppi_pairs, pae_cache, pocket_cache, permute_iface=True, perm_seed=201)
        ppi_hp.to_csv(f"{RES_DIR}/ppi_complexes/height_ppi_perm_null.tsv.gz", sep="\t", index=False, compression="gzip")
        ppi_hp_sum = summarize_ppi_perm(ppi_hp, "Standing_Height")

        h_out = {"calibration": cal_h, "benchmark": h_bench, "perm_null": hp_sum, "ppi_perm_null": ppi_hp_sum,
                 "n_ppi_tested": int(len(ppi_h)),
                 "n_ppi_sig_ge2": int((ppi_h["log10_BF_ppi_cond_m7"] >= 2.0).sum()),
                 "n_ppi_beyond_mono_ge2": int((ppi_h["log10_BF_ppi_beyond_mono"] >= 2.0).sum()),
                 "n_ppi_synergistic_ge2": int(((ppi_h["log10_BF_ppi_cond_m7"] >= 2.0) & (ppi_h["delta_synergy_log10BF"] > 0.25) & (ppi_h["both_chains_active"])).sum())}
        with open(h_done, "w") as f:
            json.dump(h_out, f, indent=2)
        master["cohorts"]["height"] = h_out
        del df_h, g_h, g_hp, ppi_h, ppi_hp; gc.collect()

    # =========================================================================
    # 2. BIPOLAR DISORDER (BipEx v2) — q-sBBMR + ppi-sBBMR + NULLS
    # =========================================================================
    b_done = f"{RES_DIR}/bipex/bipex_q_summary.json"
    if os.path.exists(b_done):
        print("\n[2/4 BIPOLAR] Loaded cached results.", flush=True)
        with open(b_done) as f:
            master["cohorts"]["bipolar"] = json.load(f)
    else:
        print("\n================ [2/4 BIPOLAR DISORDER] q-sBBMR & ppi-sBBMR ================", flush=True)
        df_b = pd.read_parquet(BIPEX_PARQUET)
        for c in ["gene_id", "gene_name", "consequence", "group", "chr", "ref", "alt"]:
            if c in df_b.columns and hasattr(df_b[c], "cat"):
                df_b[c] = df_b[c].astype(str)
        df_b = df_b[(df_b["group"] == "meta") & (~df_b["gene_name"].isin(SHM_EXCLUDED))].copy()
        m_b = attach_atlas_residue_features(map_variants_to_af_h5(df_b))
        df_b = df_b.merge(m_b, on=["chr", "pos", "ref", "alt"], how="left")
        del m_b; gc.collect()

        g_b, if_b, cal_b = run_quaternary_sbbmr(df_b, per_prot_ifaces, pae_cache, pocket_cache=pocket_cache, n_workers=N_WORKERS, permute_3d=False)
        g_b = annotate_3way_flags(g_b, load_bipex_portal(), ["gene_id"])
        g_b.to_csv(f"{RES_DIR}/bipex/bipex_quaternary_genes.tsv.gz", sep="\t", index=False, compression="gzip")
        if_b.to_csv(f"{RES_DIR}/bipex/bipex_quaternary_ifaces.tsv.gz", sep="\t", index=False, compression="gzip")

        g_bp, _, _ = run_quaternary_sbbmr(df_b, per_prot_ifaces, pae_cache, pocket_cache=pocket_cache, n_workers=N_WORKERS, permute_3d=True, perm_seed=77)
        g_bp.to_csv(f"{RES_DIR}/bipex/bipex_quaternary_perm_null.tsv.gz", sep="\t", index=False, compression="gzip")
        bp_sum = summarize_q_perm(g_bp, "BipEx_v2")
        b_bench = compute_3way_benchmark(g_b, "BipEx_v2")

        ppi_b, gmap_b = run_ppi_complex_sbbmr(df_b, ppi_pairs, pae_cache, pocket_cache, permute_iface=False)
        ppi_b.to_csv(f"{RES_DIR}/ppi_complexes/bipex_ppi_complexes.tsv.gz", sep="\t", index=False, compression="gzip")
        ppi_bp, _ = run_ppi_complex_sbbmr(df_b, ppi_pairs, pae_cache, pocket_cache, permute_iface=True, perm_seed=201, cached_gmaps=gmap_b)
        del gmap_b
        ppi_bp.to_csv(f"{RES_DIR}/ppi_complexes/bipex_ppi_perm_null.tsv.gz", sep="\t", index=False, compression="gzip")
        ppi_bp_sum = summarize_ppi_perm(ppi_bp, "BipEx_v2")

        b_out = {"calibration": cal_b, "benchmark": b_bench, "perm_null": bp_sum, "ppi_perm_null": ppi_bp_sum,
                 "n_ppi_tested": int(len(ppi_b)),
                 "n_ppi_sig_ge2": int((ppi_b["log10_BF_ppi_cond_m7"] >= 2.0).sum()),
                 "n_ppi_beyond_mono_ge2": int((ppi_b["log10_BF_ppi_beyond_mono"] >= 2.0).sum()),
                 "n_ppi_synergistic_ge2": int(((ppi_b["log10_BF_ppi_cond_m7"] >= 2.0) & (ppi_b["delta_synergy_log10BF"] > 0.25) & (ppi_b["both_chains_concordant"])).sum())}
        with open(b_done, "w") as f:
            json.dump(b_out, f, indent=2)
        master["cohorts"]["bipolar"] = b_out
        del df_b, g_b, g_bp, ppi_b, ppi_bp; gc.collect()

    dropped_ld = load_ukb_r005_dropped_set()

    # =========================================================================
    # 3. INFLAMMATORY BOWEL DISEASE (IBD / CD / UC) — q-sBBMR + ppi-sBBMR + NULLS
    # =========================================================================
    i_done = f"{RES_DIR}/ibd/ibd_q_summary.json"
    if os.path.exists(i_done):
        print("\n[3/4 IBD] Loaded cached results.", flush=True)
        with open(i_done) as f:
            master["cohorts"]["ibd"] = json.load(f)
    else:
        print("\n================ [3/4 IBD / CD / UC] q-sBBMR & ppi-sBBMR ================", flush=True)
        df_i = load_ibd_mapped(dropped_ld)
        g_i, if_i, cal_i = run_quaternary_sbbmr(df_i, per_prot_ifaces, pae_cache, pocket_cache=pocket_cache, n_workers=N_WORKERS, permute_3d=False)
        g_i = annotate_3way_flags(g_i, load_ibd_portal(), ["gene_id", "group"])
        g_i.to_csv(f"{RES_DIR}/ibd/ibd_quaternary_genes.tsv.gz", sep="\t", index=False, compression="gzip")
        if_i.to_csv(f"{RES_DIR}/ibd/ibd_quaternary_ifaces.tsv.gz", sep="\t", index=False, compression="gzip")

        df_i_only = df_i[df_i["group"] == "IBD"].copy()
        g_ip, _, _ = run_quaternary_sbbmr(df_i_only, per_prot_ifaces, pae_cache, pocket_cache=pocket_cache, n_workers=N_WORKERS, permute_3d=True, perm_seed=77)
        g_ip.to_csv(f"{RES_DIR}/ibd/ibd_quaternary_perm_null.tsv.gz", sep="\t", index=False, compression="gzip")
        ip_sum = summarize_q_perm(g_ip, "IBD")
        i_bench = compute_3way_benchmark(g_i, "IBD_CD_UC")

        ppi_i, gmap_i = run_ppi_complex_sbbmr(df_i, ppi_pairs, pae_cache, pocket_cache, permute_iface=False)
        ppi_i.to_csv(f"{RES_DIR}/ppi_complexes/ibd_ppi_complexes.tsv.gz", sep="\t", index=False, compression="gzip")
        ppi_ip, _ = run_ppi_complex_sbbmr(df_i_only, ppi_pairs, pae_cache, pocket_cache, permute_iface=True, perm_seed=201, cached_gmaps=gmap_i)
        del gmap_i
        ppi_ip.to_csv(f"{RES_DIR}/ppi_complexes/ibd_ppi_perm_null.tsv.gz", sep="\t", index=False, compression="gzip")
        ppi_ip_sum = summarize_ppi_perm(ppi_ip, "IBD")

        i_out = {"calibration": cal_i, "benchmark": i_bench, "perm_null": ip_sum, "ppi_perm_null": ppi_ip_sum,
                 "n_ppi_tested": int(len(ppi_i[ppi_i["group"] == "IBD"])),
                 "n_ppi_sig_ge2": int(ppi_i[ppi_i["log10_BF_ppi_cond_m7"] >= 2.0]["complex_id"].nunique()),
                 "n_ppi_beyond_mono_ge2": int(ppi_i[ppi_i["log10_BF_ppi_beyond_mono"] >= 2.0]["complex_id"].nunique()),
                 "n_ppi_synergistic_ge2": int(ppi_i[(ppi_i["log10_BF_ppi_cond_m7"] >= 2.0) & (ppi_i["delta_synergy_log10BF"] > 0.25) & (ppi_i["both_chains_concordant"])]["complex_id"].nunique())}
        with open(i_done, "w") as f:
            json.dump(i_out, f, indent=2)
        master["cohorts"]["ibd"] = i_out
        del df_i, df_i_only, g_i, g_ip, ppi_i, ppi_ip; gc.collect()

    # =========================================================================
    # 4. EPILEPSY (Epi25: EPI, DEE, GGE, NAFE) — q-sBBMR + ppi-sBBMR + NULLS
    # =========================================================================
    e_done = f"{RES_DIR}/epi25/epi25_q_summary.json"
    if os.path.exists(e_done):
        print("\n[4/4 EPILEPSY] Loaded cached results.", flush=True)
        with open(e_done) as f:
            master["cohorts"]["epilepsy"] = json.load(f)
    else:
        print("\n================ [4/4 EPILEPSY Epi25] q-sBBMR & ppi-sBBMR ================", flush=True)
        df_e = load_epi25_mapped(dropped_ld)
        g_e, if_e, cal_e = run_quaternary_sbbmr(df_e, per_prot_ifaces, pae_cache, pocket_cache=pocket_cache, n_workers=N_WORKERS, permute_3d=False)
        g_e = annotate_3way_flags(g_e, load_epi25_portal(), ["gene_id", "group"])
        g_e.to_csv(f"{RES_DIR}/epi25/epi25_quaternary_genes.tsv.gz", sep="\t", index=False, compression="gzip")
        if_e.to_csv(f"{RES_DIR}/epi25/epi25_quaternary_ifaces.tsv.gz", sep="\t", index=False, compression="gzip")

        df_e_epi = df_e[df_e["group"] == "EPI"].copy()
        g_ep, _, _ = run_quaternary_sbbmr(df_e_epi, per_prot_ifaces, pae_cache, pocket_cache=pocket_cache, n_workers=N_WORKERS, permute_3d=True, perm_seed=77)
        g_ep.to_csv(f"{RES_DIR}/epi25/epi25_quaternary_perm_null.tsv.gz", sep="\t", index=False, compression="gzip")
        ep_sum = summarize_q_perm(g_ep, "Epi25_EPI")
        e_bench = compute_3way_benchmark(g_e, "Epi25_All")

        ppi_e, gmap_e = run_ppi_complex_sbbmr(df_e, ppi_pairs, pae_cache, pocket_cache, permute_iface=False)
        ppi_e.to_csv(f"{RES_DIR}/ppi_complexes/epi25_ppi_complexes.tsv.gz", sep="\t", index=False, compression="gzip")
        ppi_ep, _ = run_ppi_complex_sbbmr(df_e_epi, ppi_pairs, pae_cache, pocket_cache, permute_iface=True, perm_seed=201, cached_gmaps=gmap_e)
        del gmap_e
        ppi_ep.to_csv(f"{RES_DIR}/ppi_complexes/epi25_ppi_perm_null.tsv.gz", sep="\t", index=False, compression="gzip")
        ppi_ep_sum = summarize_ppi_perm(ppi_ep, "Epi25_EPI")

        e_out = {"calibration": cal_e, "benchmark": e_bench, "perm_null": ep_sum, "ppi_perm_null": ppi_ep_sum,
                 "n_ppi_tested": int(len(ppi_e[ppi_e["group"] == "EPI"])),
                 "n_ppi_sig_ge2": int(ppi_e[ppi_e["log10_BF_ppi_cond_m7"] >= 2.0]["complex_id"].nunique()),
                 "n_ppi_beyond_mono_ge2": int(ppi_e[ppi_e["log10_BF_ppi_beyond_mono"] >= 2.0]["complex_id"].nunique()),
                 "n_ppi_synergistic_ge2": int(ppi_e[(ppi_e["log10_BF_ppi_cond_m7"] >= 2.0) & (ppi_e["delta_synergy_log10BF"] > 0.25) & (ppi_e["both_chains_concordant"])]["complex_id"].nunique())}
        with open(e_done, "w") as f:
            json.dump(e_out, f, indent=2)
        master["cohorts"]["epilepsy"] = e_out
        del df_e, df_e_epi, g_e, g_ep, ppi_e, ppi_ep; gc.collect()

    master["total_elapsed_sec"] = round(time.time() - t0, 1)
    with open(f"{RES_DIR}/all_cohorts_quaternary_master_summary.json", "w") as f:
        json.dump(master, f, indent=2)
    print(f"\n=== ALL 4 COHORTS + 8 PERMUTATION NULLS (SINGLE-GENE + CROSS-GENE PPI) COMPLETE IN {master['total_elapsed_sec']}s ===", flush=True)


if __name__ == "__main__":
    main()
