"""
Quaternary Biological Assembly, PPI/DNA/RNA Interface & PAE-Weighted 3D Spatial
Bayesian Meta-Regression Engines (`q-sBBMR` & `q-sBGMR-RE`).

Evaluates four orthogonal quaternary & PAE-weighted structural channels across every
gene in case-control (Bipolar, Epilepsy, IBD) and quantitative (Standing Height) WES:
  - Q1_Hetero_PPI:       Heteromeric PPI interfaces (per-partner + pan-surface, PDBe-KB + HuMap AF-Multimer)
  - Q2_Homomer_Assembly: Homomeric biological assembly interfaces (dimers/tetramers/oligomers, PDBe-KB)
  - Q3_DNA_RNA:          Experimental Protein-DNA, Protein-RNA & Peptide interfaces (PDBe-KB + BioLiP2)
  - Q4_PAE_Domain:       AlphaFold v6 PAE-weighted 3D distance kernels (D_PAE = sqrt(d^2 + PAE^2)),
                         PAE-coupled inter-domain latches (|Δseq|>=50, PAE<=5A), and rigid PAE domains

Strictly benchmarked 3-way head-to-head on identical variants and covariates:
  1. Standard Non-Spatial Meta-Regression (M1-M7: pLoF, AlphaMissense, Constraint)
  2. Monomer 3D AlphaFold Pocket Spatial Meta-Regression (v2: Pocket x AM + Pure Pocket)
  3. Quaternary + Interface + PAE-Weighted Spatial Meta-Regression (`q-sBBMR` / `q-sBGMR-RE`),
     reporting BOTH:
       - log10_BF_quat_cond:        conditioned on non-spatial baseline M7
       - log10_BF_quat_beyond_mono: DOUBLE-CONDITIONED strictly above [M7, winning monomer pocket psi*]
         so only true quaternary/interface/PAE signals beyond monomer 3D pockets survive!
"""
from __future__ import annotations

import math
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.special import expit, logsumexp

sys.path.insert(0, "/Users/bonanza/.gemini/antigravity/scratch/betabinom-metaregression/src")
sys.path.insert(0, "/Users/bonanza/.gemini/antigravity/scratch/gaussian-metaregression/src")
sys.path.insert(0, "/Users/bonanza/.gemini/antigravity/scratch/spatial-metaregression/src")
sys.path.insert(0, "/Users/bonanza/.gemini/antigravity/scratch/mechanistic-spatial-metaregression/src")
sys.path.insert(0, "/Users/bonanza/.gemini/antigravity/scratch/multimer-interface-metaregression/src")

from bbmr.engine import (
    BBMRConfig,
    MOD_SPECS,
    calibrate_cohort,
    fit_gene_laplace,
    hybrid_bb_kernel,
)
from bgmr.engine import (
    BGMRConfig,
    calibrate_gaussian_cohort,
    fit_gaussian_exact,
)
from spatial_metareg import (
    ATLAS_H5_DEFAULT,
    PRIOR_SCALES,
    _quad_laplace_screen,
    build_gene_spatial_bases,
    load_pocket_cache,
)
from mechanistic_spatial_engine import _eval_channel_bb_fast
from quaternary_atlas_loader import build_quaternary_and_pae_bases

QUAT_CHANNELS: Tuple[str, ...] = (
    "Q1_Hetero_PPI",
    "Q2_Homomer_Assembly",
    "Q3_DNA_RNA",
    "Q4_PAE_Domain",
)
QUAT_PRIOR_SCALES: Tuple[float, ...] = (0.25, 0.50, 1.00)


def _eval_quat_channel_bb(
    bases_ch: List[np.ndarray],
    x_am_sp: np.ndarray,
    w0: np.ndarray,
    W0: float,
    y, c, is_m, b_m, w_m_eff, m1_fb, ge2_fb, off, phi_g,
    ones, th_int_mid, lmb0, g_u0, w_u0, tau_nuis,
    act_m7, X_func_base, prior_func_base, th_func0, lm_func0, g_f0, w_f0,
    has_mono_cond, X_mono_base, prior_mono_base, th_mono0, lm_mono0, g_m0, w_m0,
    prior_scales, mid_scale, ln10, ln_s,
):
    """
    Evaluate one quaternary/PAE channel (both AM-weighted and Raw) under:
      1. Unconditional (vs intercept)
      2. Conditional above M7 (vs non-spatial baseline)
      3. Double-conditioned above [M7, winning monomer 3D pocket] (strictly beyond monomer spatial!)
    Returns dict with exact BMA log10 BFs and per-candidate arrays for fine-mapping.
    """
    K = len(bases_ch)
    if K == 0:
        return None
    lnK = math.log(K)
    ln2 = math.log(2.0)
    Psi_raw = np.column_stack(bases_ch)
    Psi_am = Psi_raw * x_am_sp[:, None]

    def cmat(P):
        return P - (w0 @ P)[None, :] / W0

    res_modes = {}
    for mtag, Pmat in (("AM", Psi_am), ("Raw", Psi_raw)):
        if float(np.ptp(Pmat)) < 1e-7:
            res_modes[mtag] = (
                np.full(K, lmb0), np.full(K, lm_func0), np.full(K, lm_mono0),
                np.zeros(K), np.zeros(K), np.ones(K),
            )
            continue
        Pc = cmat(Pmat)
        # 1 & 2: Unconditional + M7-conditional via exact Schur + Newton refinement
        lm_u, lm_c, gam_u, gam_c, se_u = _eval_channel_bb_fast(
            Pc, y, c, is_m, b_m, w_m_eff, m1_fb, ge2_fb, off, phi_g,
            ones, th_int_mid, lmb0, g_u0, w_u0, tau_nuis,
            act_m7, X_func_base, prior_func_base, th_func0, lm_func0, g_f0, w_f0,
            prior_scales, mid_scale, ln10, ln_s,
        )
        # 3: Double-conditioned strictly above [M7, monomer_top_pocket]
        if has_mono_cond:
            dlm_bm, gam_bm, _ = _quad_laplace_screen(
                Pc, g_m0, w_m0, X_mono_base, 1.0 / (prior_mono_base ** 2), prior_scales
            )
            lm_bm = lm_mono0 + dlm_bm
            ref_bm = set(np.where(dlm_bm >= 0.55 * ln10)[0].tolist())
            b0_bm = int(np.argmax(dlm_bm))
            if dlm_bm[b0_bm] >= 0.45 * ln10:
                ref_bm.add(b0_bm)
            for k_i in ref_bm:
                X_bm = np.column_stack([X_mono_base, Pc[:, k_i]])
                th_bm = np.append(th_mono0, float(np.clip(gam_bm[k_i], -3.0, 3.0)))
                lms = []
                for s in prior_scales:
                    lm_v, th_bm, _ = fit_gene_laplace(
                        y, c, is_m, b_m, w_m_eff, m1_fb, ge2_fb, off,
                        X_bm, np.append(prior_mono_base, s), phi_g, th_bm
                    )
                    lms.append(lm_v)
                lm_bm[k_i] = float(logsumexp(lms) - ln_s)
        else:
            lm_bm = lm_c.copy()
        res_modes[mtag] = (lm_u, lm_c, lm_bm, gam_u, gam_c, se_u)

    dlm_u_am = float(logsumexp(res_modes["AM"][0]) - lnK - lmb0)
    dlm_u_rw = float(logsumexp(res_modes["Raw"][0]) - lnK - lmb0)
    dlm_c_am = float(logsumexp(res_modes["AM"][1]) - lnK - lm_func0)
    dlm_c_rw = float(logsumexp(res_modes["Raw"][1]) - lnK - lm_func0)
    dlm_bm_am = float(logsumexp(res_modes["AM"][2]) - lnK - lm_mono0)
    dlm_bm_rw = float(logsumexp(res_modes["Raw"][2]) - lnK - lm_mono0)

    dlm_u = float(logsumexp([dlm_u_am, dlm_u_rw]) - ln2)
    dlm_c = float(logsumexp([dlm_c_am, dlm_c_rw]) - ln2)
    dlm_bm = float(logsumexp([dlm_bm_am, dlm_bm_rw]) - ln2)

    win_mode = "AM" if max(dlm_bm_am, dlm_c_am, dlm_u_am) >= max(dlm_bm_rw, dlm_c_rw, dlm_u_rw) else "Raw"
    lm_u_w, lm_c_w, lm_bm_w, gam_u_w, gam_c_w, se_u_w = res_modes[win_mode]
    best_k = int(np.argmax(lm_bm_w if dlm_bm >= dlm_c else lm_c_w))

    return {
        "dlm_u": dlm_u, "dlm_c": dlm_c, "dlm_bm": dlm_bm,
        "l10_u": dlm_u / ln10, "l10_c": dlm_c / ln10, "l10_bm": dlm_bm / ln10,
        "win_mode": win_mode, "best_k": best_k, "K": K,
        "top_bf_u": float((lm_u_w[best_k] - lmb0) / ln10),
        "top_bf_c": float((lm_c_w[best_k] - lm_func0) / ln10),
        "top_bf_bm": float((lm_bm_w[best_k] - lm_mono0) / ln10),
        "top_gamma": float(gam_u_w[best_k]),
        "top_gamma_se": float(se_u_w[best_k]),
        "top_psi_raw": bases_ch[best_k],
        "top_psi_eff": (Psi_am if win_mode == "AM" else Psi_raw)[:, best_k],
    }


def _worker_q_sbbmr(args):
    """Multiprocessing worker for Quaternary/Interface/PAE-weighted Beta-Binomial Meta-Regression."""
    (chunk, phi_c, tau0, cfg_d) = args
    prior_scales = cfg_d["prior_scales"]
    q_scales = cfg_d["quat_prior_scales"]
    nuis_sd = cfg_d["nuisance_intercept_sd"]
    od_trig = cfg_d["gene_overdisp_trigger"]
    max_rho = cfg_d["max_gene_rho"]
    min_phi = cfg_d["min_gene_phi"]
    permute_3d = cfg_d["permute_3d"]
    perm_seed = cfg_d["perm_seed"]

    ln10 = math.log(10.0)
    ln2 = math.log(2.0)
    ln3 = math.log(3.0)
    ln_s = math.log(len(prior_scales))
    ln_qs = math.log(len(q_scales))
    mid_scale = prior_scales[min(1, len(prior_scales) - 1)]
    mid_qscale = q_scales[min(1, len(q_scales) - 1)]

    gene_out = []
    iface_out = []

    for pkt in chunk:
        (
            gid, gname, uid, grp,
            y, c, is_m, b_m, w_m, off, X_raw, x_am_sp, am_prob_raw,
            n_plof, n_model,
            pdb_fns, aa_pos, aa_chg, xyz, plddt, burial, pocket_prox,
            g_pmap, q_info, pae_tuple,
        ) = pkt
        n = len(y)
        m = y + c
        m1_fb = (~is_m) & (m == 1.0)
        ge2_fb = (~is_m) & (m >= 2.0)

        w0 = np.where(is_m, w_m, m * expit(off) * (1.0 - expit(off)))
        W0 = float(np.sum(w0))
        if W0 <= 1e-12:
            continue

        # Gene-level overdispersion audit (exact BBMR parity)
        w_m_eff = w_m
        phi_g = phi_c
        r_m = y - m * expit(off)
        v_exp = np.where(is_m, 1.0 / np.maximum(w_m, 1e-12), m * expit(off) * (1.0 - expit(off)))
        q_ge2 = (~is_m) & (m >= 2.0)
        if np.sum(q_ge2) >= 5:
            chi2_ge2 = float(np.sum((r_m[q_ge2] ** 2) / np.maximum(v_exp[q_ge2], 1e-12)))
            df_ge2 = int(np.sum(q_ge2))
            if chi2_ge2 / max(df_ge2, 1) > od_trig:
                rho_est = min(max_rho, max(0.0, (chi2_ge2 / df_ge2 - 1.0) / max(float(np.mean(m[q_ge2] - 1.0)), 1.0)))
                if rho_est > 1e-4:
                    phi_g = max(min_phi, min(phi_c, (1.0 - rho_est) / rho_est))

        tau_nuis = math.hypot(tau0, nuis_sd)
        ones = np.ones((n, 1), dtype=np.float64)
        Xc = X_raw - (w0 @ X_raw) / W0

        mid_idx = min(1, len(prior_scales) - 1)
        lm00, th00, _ = fit_gene_laplace(
            y, c, is_m, b_m, w_m_eff, m1_fb, ge2_fb, off, ones, np.array([tau0]), phi_g
        )

        # Standard Non-Spatial M1-M7 (fast M0+M7 under permute_3d, full M1-M7 on real data)
        act_m7 = [col for col in (0, 1, 2) if np.ptp(Xc[:, col]) > 1e-6]
        if permute_3d:
            lmb0, th_int_mid, _ = fit_gene_laplace(
                y, c, is_m, b_m, w_m_eff, m1_fb, ge2_fb, off, ones, np.array([tau_nuis]), phi_g, th00
            )
            if act_m7:
                X_func_base = np.hstack([ones, Xc[:, act_m7]])
                prior_func_base = np.array([tau_nuis] + [mid_scale] * len(act_m7), dtype=np.float64)
                th_b7 = np.zeros(1 + len(act_m7), dtype=np.float64); th_b7[0] = th_int_mid[0]
                lm_func0, th_func0, _ = fit_gene_laplace(
                    y, c, is_m, b_m, w_m_eff, m1_fb, ge2_fb, off, X_func_base, prior_func_base, phi_g, th_b7
                )
            else:
                X_func_base, prior_func_base, lm_func0, th_func0 = ones, np.array([tau_nuis]), lmb0, th_int_mid
            lm_bma = lm_func0
            lm_nonspatial = lm_func0
            l10_bf_flat = (lm_nonspatial - lm00) / ln10
        else:
            lm10_list = []
            th_int_mid = th00
            th_prev = th00
            for idx_s, s in enumerate(prior_scales):
                lm_s, th_prev, _ = fit_gene_laplace(
                    y, c, is_m, b_m, w_m_eff, m1_fb, ge2_fb, off,
                    ones, np.array([math.hypot(tau0, s)]), phi_g, th_prev
                )
                lm10_list.append(lm_s)
                if idx_s == mid_idx:
                    th_int_mid = th_prev
            lm_m0 = float(logsumexp(lm10_list) - ln_s)
            lmb0 = lm10_list[mid_idx]
            lm_mods = []
            lm_func0 = lmb0
            th_func0 = th_int_mid.copy()
            for m_name, cols in MOD_SPECS:
                act = [col for col in cols if np.ptp(Xc[:, col]) > 1e-6]
                if not act:
                    lm_mods.append(lmb0)
                    continue
                Xm = np.hstack([ones, Xc[:, act]])
                lms = []
                th_cur = np.zeros(1 + len(act), dtype=np.float64); th_cur[0] = th_int_mid[0]
                for idx_s, s in enumerate(prior_scales):
                    pr_v = np.array([tau_nuis] + [s] * len(act), dtype=np.float64)
                    lm_v, th_cur, _ = fit_gene_laplace(
                        y, c, is_m, b_m, w_m_eff, m1_fb, ge2_fb, off, Xm, pr_v, phi_g, th_cur
                    )
                    lms.append(lm_v)
                    if len(cols) == 3 and idx_s == mid_idx:
                        th_func0 = th_cur.copy()
                        lm_func0 = lm_v
                lm_mods.append(float(logsumexp(lms) - ln_s))
            lm_bma = float(logsumexp(lm_mods) - math.log(len(lm_mods)))
            lm_slope_only = lm00 + (lm_bma - lmb0)
            lm_nonspatial = float(logsumexp([lm_m0, lm_slope_only, lm_bma]) - ln3)
            l10_bf_flat = (lm_nonspatial - lm00) / ln10
            X_func_base = np.hstack([ones, Xc[:, act_m7]]) if act_m7 else ones
            prior_func_base = np.array([tau_nuis] + [mid_scale] * len(act_m7), dtype=np.float64) if act_m7 else np.array([tau_nuis])

        _, g_u0, w_u0 = hybrid_bb_kernel(
            y, c, is_m, b_m, w_m_eff, m1_fb, ge2_fb, off, ones @ th_int_mid, phi_g
        )

        if act_m7:
            _, g_f0, w_f0 = hybrid_bb_kernel(
                y, c, is_m, b_m, w_m_eff, m1_fb, ge2_fb, off, X_func_base @ th_func0, phi_g
            )
        else:
            g_f0, w_f0 = g_u0, w_u0

        # Permutation mode: jointly permute residue positions + 3D coords across all mapped missense/coding residues!
        aa_use, xyz_use, pld_use, bur_use, ppr_use = aa_pos, xyz, plddt, burial, pocket_prox
        if permute_3d:
            rng = np.random.default_rng((abs(hash(f"{gid}_{grp}")) + perm_seed * 1000003) % (2**32))
            mapped_idx = np.where((aa_pos >= 1) & np.isfinite(xyz[:, 0]))[0]
            if len(mapped_idx) >= 4:
                perm = rng.permutation(mapped_idx)
                aa_use = aa_pos.copy(); aa_use[mapped_idx] = aa_pos[perm]
                xyz_use = xyz.copy(); xyz_use[mapped_idx] = xyz[perm]
                pld_use = plddt.copy(); pld_use[mapped_idx] = plddt[perm]
                bur_use = burial.copy(); bur_use[mapped_idx] = burial[perm]
                ppr_use = pocket_prox.copy(); ppr_use[mapped_idx] = pocket_prox[perm]

        # ---- Step A: Monomer 3D Pocket Spatial Baseline (exact v2 parity) ----
        mono_bases, mono_meta, _ = build_gene_spatial_bases(
            pdb_fns, aa_use, xyz_use, pld_use, bur_use, ppr_use, g_pmap
        )
        n_mono = len(mono_bases)
        l10_mono_sp = 0.0; l10_mono_cond = 0.0; l10_mono_unif = l10_bf_flat
        has_mono_cond = False
        X_mono_base, prior_mono_base, th_mono0, lm_mono0, g_m0, w_m0 = (
            X_func_base, prior_func_base, th_func0, lm_func0, g_f0, w_f0
        )

        if n_mono >= 1:
            Psi_m_raw = np.column_stack(mono_bases)
            Psi_m_am = Psi_m_raw * x_am_sp[:, None]
            lnKm = math.log(n_mono)
            m_am = _eval_channel_bb_fast(
                Psi_m_am - (w0 @ Psi_m_am)[None, :] / W0,
                y, c, is_m, b_m, w_m_eff, m1_fb, ge2_fb, off, phi_g,
                ones, th_int_mid, lmb0, g_u0, w_u0, tau_nuis,
                act_m7, X_func_base, prior_func_base, th_func0, lm_func0, g_f0, w_f0,
                prior_scales, mid_scale, ln10, ln_s,
            )
            m_rw = _eval_channel_bb_fast(
                Psi_m_raw - (w0 @ Psi_m_raw)[None, :] / W0,
                y, c, is_m, b_m, w_m_eff, m1_fb, ge2_fb, off, phi_g,
                ones, th_int_mid, lmb0, g_u0, w_u0, tau_nuis,
                act_m7, X_func_base, prior_func_base, th_func0, lm_func0, g_f0, w_f0,
                prior_scales, mid_scale, ln10, ln_s,
            )
            dlm_mu = float(logsumexp([logsumexp(m_am[0]) - lnKm - lmb0, logsumexp(m_rw[0]) - lnKm - lmb0]) - ln2)
            dlm_mc = float(logsumexp([logsumexp(m_am[1]) - lnKm - lm_func0, logsumexp(m_rw[1]) - lnKm - lm_func0]) - ln2)
            l10_mono_sp = dlm_mu / ln10
            l10_mono_cond = dlm_mc / ln10
            lm_m_joint = float(logsumexp([lm00 + dlm_mu, lmb0 + dlm_mu, lm_bma + dlm_mc]) - ln3)
            l10_mono_unif = (float(logsumexp([lm_nonspatial, lm_m_joint]) - ln2) - lm00) / ln10

            # Build monomer-conditioned baseline [M7, best_monomer_pocket_basis] so quaternary tests
            # strictly isolate signals BEYOND monomer 3D pockets!
            if max(l10_mono_sp, l10_mono_cond) >= 0.30:
                if float(np.max(m_am[1])) >= float(np.max(m_rw[1])):
                    best_mk = int(np.argmax(m_am[1]))
                    psi_m_best = Psi_m_am[:, best_mk]
                else:
                    best_mk = int(np.argmax(m_rw[1]))
                    psi_m_best = Psi_m_raw[:, best_mk]
                psi_mc = psi_m_best - float(w0 @ psi_m_best) / W0
                if float(np.ptp(psi_mc)) > 1e-6:
                    X_mono_base = np.column_stack([X_func_base, psi_mc])
                    prior_mono_base = np.append(prior_func_base, mid_scale)
                    lm_mono0, th_mono0, _ = fit_gene_laplace(
                        y, c, is_m, b_m, w_m_eff, m1_fb, ge2_fb, off,
                        X_mono_base, prior_mono_base, phi_g, np.append(th_func0, 0.0)
                    )
                    _, g_m0, w_m0 = hybrid_bb_kernel(
                        y, c, is_m, b_m, w_m_eff, m1_fb, ge2_fb, off, X_mono_base @ th_mono0, phi_g
                    )
                    has_mono_cond = True

        # ---- Step B: Four Quaternary, Interface & PAE-Weighted Channels ----
        q_dict = build_quaternary_and_pae_bases(aa_use, xyz_use, pld_use, q_info, pae_tuple)
        ch_eval = {}
        active_chs = []
        for ch_name in QUAT_CHANNELS:
            b_list, m_list = q_dict[ch_name]
            if len(b_list) == 0:
                continue
            ev = _eval_quat_channel_bb(
                b_list, x_am_sp, w0, W0,
                y, c, is_m, b_m, w_m_eff, m1_fb, ge2_fb, off, phi_g,
                ones, th_int_mid, lmb0, g_u0, w_u0, tau_nuis,
                act_m7, X_func_base, prior_func_base, th_func0, lm_func0, g_f0, w_f0,
                has_mono_cond, X_mono_base, prior_mono_base, th_mono0, lm_mono0, g_m0, w_m0,
                q_scales, mid_qscale, ln10, ln_qs,
            )
            if ev is not None:
                ev["meta_list"] = m_list
                ch_eval[ch_name] = ev
                active_chs.append(ch_name)

        n_quat_cands = sum(len(q_dict[c][0]) for c in QUAT_CHANNELS)
        l10_q1_u = ch_eval["Q1_Hetero_PPI"]["l10_u"] if "Q1_Hetero_PPI" in ch_eval else 0.0
        l10_q1_c = ch_eval["Q1_Hetero_PPI"]["l10_c"] if "Q1_Hetero_PPI" in ch_eval else 0.0
        l10_q1_bm = ch_eval["Q1_Hetero_PPI"]["l10_bm"] if "Q1_Hetero_PPI" in ch_eval else 0.0

        l10_q2_u = ch_eval["Q2_Homomer_Assembly"]["l10_u"] if "Q2_Homomer_Assembly" in ch_eval else 0.0
        l10_q2_c = ch_eval["Q2_Homomer_Assembly"]["l10_c"] if "Q2_Homomer_Assembly" in ch_eval else 0.0
        l10_q2_bm = ch_eval["Q2_Homomer_Assembly"]["l10_bm"] if "Q2_Homomer_Assembly" in ch_eval else 0.0

        l10_q3_u = ch_eval["Q3_DNA_RNA"]["l10_u"] if "Q3_DNA_RNA" in ch_eval else 0.0
        l10_q3_c = ch_eval["Q3_DNA_RNA"]["l10_c"] if "Q3_DNA_RNA" in ch_eval else 0.0
        l10_q3_bm = ch_eval["Q3_DNA_RNA"]["l10_bm"] if "Q3_DNA_RNA" in ch_eval else 0.0

        l10_q4_u = ch_eval["Q4_PAE_Domain"]["l10_u"] if "Q4_PAE_Domain" in ch_eval else 0.0
        l10_q4_c = ch_eval["Q4_PAE_Domain"]["l10_c"] if "Q4_PAE_Domain" in ch_eval else 0.0
        l10_q4_bm = ch_eval["Q4_PAE_Domain"]["l10_bm"] if "Q4_PAE_Domain" in ch_eval else 0.0

        # Exact multiplicity-adjusted Quaternary BMA across active channels
        l10_q_sp = 0.0; l10_q_cond = 0.0; l10_q_bm = 0.0; l10_q_unif = l10_mono_unif
        l10_iface_cond = 0.0; l10_iface_bm = 0.0  # Pure Q1+Q2+Q3 macromolecular interface BMA!
        dom_ch = ""; top_meta: dict = {}; top_mode = ""
        top_bf_u = 0.0; top_bf_c = 0.0; top_bf_bm = 0.0; top_gamma = 0.0; top_gamma_se = 0.0
        top_sum_y = 0; top_sum_c = 0; top_n_enr = 0; top_lovo = float("nan"); top_var_str = ""

        if active_chs:
            lnC = math.log(len(active_chs))
            dlm_qu = float(logsumexp([ch_eval[k]["dlm_u"] for k in active_chs]) - lnC)
            dlm_qc = float(logsumexp([ch_eval[k]["dlm_c"] for k in active_chs]) - lnC)
            dlm_qbm = float(logsumexp([ch_eval[k]["dlm_bm"] for k in active_chs]) - lnC)
            l10_q_sp = dlm_qu / ln10
            l10_q_cond = dlm_qc / ln10
            l10_q_bm = dlm_qbm / ln10

            # Pure macromolecular interface BMA (Q1 Hetero PPI + Q2 Homomer + Q3 DNA/RNA)
            iface_chs = [k for k in ("Q1_Hetero_PPI", "Q2_Homomer_Assembly", "Q3_DNA_RNA") if k in ch_eval]
            if iface_chs:
                lnIC = math.log(len(iface_chs))
                l10_iface_cond = float((logsumexp([ch_eval[k]["dlm_c"] for k in iface_chs]) - lnIC) / ln10)
                l10_iface_bm = float((logsumexp([ch_eval[k]["dlm_bm"] for k in iface_chs]) - lnIC) / ln10)

            # Unified Quaternary + Monomer + Non-spatial posterior marginal likelihood
            lm_q_joint = float(logsumexp([lm00 + dlm_qu, lmb0 + dlm_qu, lm_bma + dlm_qc]) - ln3)
            if n_mono >= 1:
                lm_mono_part = float(logsumexp([lm00 + l10_mono_sp * ln10, lmb0 + l10_mono_sp * ln10, lm_bma + l10_mono_cond * ln10]) - ln3)
                lm_struct_all = float(logsumexp([lm_mono_part, lm_q_joint]) - ln2)
            else:
                lm_struct_all = lm_q_joint
            l10_q_unif = (float(logsumexp([lm_nonspatial, lm_struct_all]) - ln2) - lm00) / ln10

            # Dominant quaternary channel (preferring strongest beyond-monomer / conditional signal)
            dom_ch = max(active_chs, key=lambda k: max(ch_eval[k]["l10_bm"], ch_eval[k]["l10_c"], ch_eval[k]["l10_u"]))
            ev_w = ch_eval[dom_ch]
            bk = ev_w["best_k"]
            top_meta = ev_w["meta_list"][bk]
            top_mode = ev_w["win_mode"]
            top_bf_u = ev_w["top_bf_u"]
            top_bf_c = ev_w["top_bf_c"]
            top_bf_bm = ev_w["top_bf_bm"]
            top_gamma = ev_w["top_gamma"]
            top_gamma_se = ev_w["top_gamma_se"]

            if not permute_3d:
                psi_r = ev_w["top_psi_raw"]
                psi_e = ev_w["top_psi_eff"]
                in_i = psi_r >= 0.45
                top_sum_y = int(np.sum(y[in_i]))
                top_sum_c = int(np.sum(c[in_i]))
                res_var = y - m * expit(off)
                dir_s = 1.0 if top_gamma >= 0.0 else -1.0
                enr_sc = dir_s * res_var * psi_e
                top_n_enr = int(np.sum(in_i & (enr_sc > 0.0)))

                if max(l10_q_cond, l10_q_bm, l10_iface_cond, l10_q_unif, top_bf_c) >= 1.5:
                    in_idx = np.where(in_i)[0]
                    ord_v = in_idx[np.argsort(-enr_sc[in_idx])[:6]]
                    parts = []
                    for i in ord_v:
                        if not aa_chg[i]:
                            continue
                        am_s = f",AM={am_prob_raw[i]:.2f}" if np.isfinite(am_prob_raw[i]) else ""
                        parts.append(f"{aa_chg[i]}({int(y[i])}:{int(c[i])}{am_s})")
                    top_var_str = "; ".join(parts)

                    # Exact LOVO audit on top interface
                    if len(in_idx) >= 3:
                        drop_i = int(ord_v[0])
                        keep = np.ones(n, dtype=bool)
                        keep[drop_i] = False
                        yk, ck, is_mk = y[keep], c[keep], is_m[keep]
                        b_mk, w_mk = b_m[keep], w_m_eff[keep]
                        m1k, ge2k, offk = m1_fb[keep], ge2_fb[keep], off[keep]
                        onesk, w0k = ones[keep], w0[keep]
                        psik = psi_e[keep]
                        psikc = psik - float(w0k @ psik) / max(float(np.sum(w0k)), 1e-9)
                        lmb0_k, th_k0, _ = fit_gene_laplace(
                            yk, ck, is_mk, b_mk, w_mk, m1k, ge2k, offk, onesk, np.array([tau_nuis]), phi_g
                        )
                        X_spk = np.column_stack([onesk[:, 0], psikc])
                        th_spk = np.array([th_k0[0], 0.0], dtype=np.float64)
                        lms_k = []
                        for s in q_scales:
                            lm_kv, th_spk, _ = fit_gene_laplace(
                                yk, ck, is_mk, b_mk, w_mk, m1k, ge2k, offk,
                                X_spk, np.array([tau_nuis, s]), phi_g, th_spk
                            )
                            lms_k.append(lm_kv)
                        top_lovo = (float(logsumexp(lms_k) - ln_qs) - lmb0_k) / ln10

                    # Record per-channel breakdown for all active channels on signal genes
                    for cname_i in active_chs:
                        evi = ch_eval[cname_i]
                        mdi = evi["meta_list"][evi["best_k"]]
                        if max(evi["l10_c"], evi["l10_bm"], evi["l10_u"]) >= 1.2:
                            iface_out.append({
                                "gene_id": gid, "gene_name": gname, "uniprot_id": uid, "group": grp,
                                "channel": cname_i, "kind": mdi.get("kind", ""),
                                "partner_acc": mdi.get("partner_acc", ""),
                                "partner_gene": mdi.get("partner_gene", ""),
                                "source": mdi.get("source", ""),
                                "pdbs": mdi.get("pdbs", ""),
                                "pDockQ": mdi.get("pDockQ"),
                                "n_iface_residues": mdi.get("n_iface_residues", 0),
                                "iface_span": mdi.get("iface_span", ""),
                                "bf_uncond": round(evi["l10_u"], 4),
                                "bf_cond_m7": round(evi["l10_c"], 4),
                                "bf_beyond_mono": round(evi["l10_bm"], 4),
                                "gamma": round(evi["top_gamma"], 4),
                                "mode": evi["win_mode"],
                            })

        pae_n_dom = int(pae_tuple[3]) if pae_tuple is not None else 0
        pae_art = float(pae_tuple[4]) if pae_tuple is not None else float("nan")

        gene_out.append({
            "gene_id": gid, "gene_name": gname, "uniprot_id": uid, "group": grp,
            "n_variants": n, "n_plof": n_plof, "n_mono_pockets": n_mono, "n_quat_cands": n_quat_cands,
            "has_hetero_ppi": "Q1_Hetero_PPI" in ch_eval,
            "has_homomer": "Q2_Homomer_Assembly" in ch_eval,
            "has_dna_rna": "Q3_DNA_RNA" in ch_eval,
            "has_pae": "Q4_PAE_Domain" in ch_eval,
            "pae_n_rigid_domains": pae_n_dom,
            "pae_frac_linker_art": round(pae_art, 4) if np.isfinite(pae_art) else float("nan"),
            "log10_BF_flat": round(float(l10_bf_flat), 5),
            "log10_BF_mono_spatial": round(float(l10_mono_sp), 5),
            "log10_BF_mono_cond": round(float(l10_mono_cond), 5),
            "log10_BF_mono_unified": round(float(l10_mono_unif), 5),
            "log10_BF_q1_hetero": round(float(l10_q1_u), 5),
            "log10_BF_q1_hetero_cond": round(float(l10_q1_c), 5),
            "log10_BF_q1_hetero_beyond_mono": round(float(l10_q1_bm), 5),
            "log10_BF_q2_homomer": round(float(l10_q2_u), 5),
            "log10_BF_q2_homomer_cond": round(float(l10_q2_c), 5),
            "log10_BF_q2_homomer_beyond_mono": round(float(l10_q2_bm), 5),
            "log10_BF_q3_dnarna": round(float(l10_q3_u), 5),
            "log10_BF_q3_dnarna_cond": round(float(l10_q3_c), 5),
            "log10_BF_q3_dnarna_beyond_mono": round(float(l10_q3_bm), 5),
            "log10_BF_q4_pae": round(float(l10_q4_u), 5),
            "log10_BF_q4_pae_cond": round(float(l10_q4_c), 5),
            "log10_BF_q4_pae_beyond_mono": round(float(l10_q4_bm), 5),
            "log10_BF_iface_cond": round(float(l10_iface_cond), 5),
            "log10_BF_iface_beyond_mono": round(float(l10_iface_bm), 5),
            "log10_BF_quat_spatial": round(float(l10_q_sp), 5),
            "log10_BF_quat_cond": round(float(l10_q_cond), 5),
            "log10_BF_quat_beyond_mono": round(float(l10_q_bm), 5),
            "log10_BF_quat_unified": round(float(l10_q_unif), 5),
            "delta_unif_quat_vs_mono": round(float(l10_q_unif - l10_mono_unif), 5),
            "delta_unif_quat_vs_flat": round(float(l10_q_unif - l10_bf_flat), 5),
            "dominant_channel": dom_ch,
            "top_iface_kind": top_meta.get("kind", ""),
            "top_partner_acc": top_meta.get("partner_acc", ""),
            "top_partner_gene": top_meta.get("partner_gene", ""),
            "top_iface_source": top_meta.get("source", ""),
            "top_iface_pdbs": top_meta.get("pdbs", ""),
            "top_iface_pdockq": top_meta.get("pDockQ"),
            "top_iface_n_res": int(top_meta.get("n_iface_residues", 0)) if top_meta else 0,
            "top_iface_span": top_meta.get("iface_span", ""),
            "top_subunit_class": top_meta.get("subunit_class", q_info.get("subunit_class", "") if q_info else ""),
            "top_iface_mode": top_mode,
            "top_iface_bf_u": round(float(top_bf_u), 4),
            "top_iface_bf_c": round(float(top_bf_c), 4),
            "top_iface_bf_bm": round(float(top_bf_bm), 4),
            "top_iface_gamma": round(float(top_gamma), 4),
            "top_iface_gamma_se": round(float(top_gamma_se), 4),
            "top_iface_direction": "Risk (+)" if top_gamma >= 0.0 else "Protective (-)",
            "top_iface_lovo": round(float(top_lovo), 4) if np.isfinite(top_lovo) else float("nan"),
            "top_iface_sum_y": top_sum_y,
            "top_iface_sum_c": top_sum_c,
            "top_iface_n_enr": top_n_enr,
            "top_iface_variants": top_var_str,
        })

    return gene_out, iface_out


def run_quaternary_sbbmr(
    df_in: pd.DataFrame,
    per_prot_ifaces: Dict[str, dict],
    pae_cache: Dict[str, tuple],
    atlas_h5: str = ATLAS_H5_DEFAULT,
    pocket_cache: Optional[Dict[str, tuple]] = None,
    n_workers: int = 10,
    min_variants: int = 25,
    permute_3d: bool = False,
    perm_seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[Dict[str, object]]]:
    t0 = time.time()
    cfg = BBMRConfig(min_variants=min_variants, n_workers=n_workers)
    plof_set = set(cfg.plof_consequences) | {"pLoF"}
    eps = cfg.clip_prob_eps

    df = df_in[(df_in["ac_case"] + df_in["ac_ctrl"]) >= 1].copy().reset_index(drop=True)
    if "group" not in df.columns:
        df["group"] = "all"
    if "beta_hybrid" in df.columns and "beta" not in df.columns:
        df["beta"] = df["beta_hybrid"]
    if "var_hybrid" in df.columns and "var_beta" not in df.columns:
        df["var_beta"] = df["var_hybrid"]
    if pocket_cache is None:
        needed = set(df["pdb_filename"].dropna().astype(str).unique()) - {""}
        pocket_cache = load_pocket_cache(atlas_h5, needed_pdbs=needed)

    all_genes, all_ifaces, cal_list = [], [], []
    groups = list(pd.unique(df["group"].astype(str)))

    for grp in groups:
        tg = time.time()
        sub = df[df["group"].astype(str) == grp].reset_index(drop=True)
        is_m_all, b_m_all, w_m_all, off_all, lam_meta, phi_c, tau0, n_strata = calibrate_cohort(sub, cfg)
        phi_c, tau0 = float(phi_c), float(tau0)

        p_con_raw = pd.to_numeric(sub["prob_0"], errors="coerce")
        p_con_fill = float(p_con_raw.mean()) if p_con_raw.notna().any() else 0.1
        x_con_all = -np.log1p(-np.clip(p_con_raw.fillna(p_con_fill).to_numpy(np.float64), eps, 1.0 - eps))

        p_am_raw = pd.to_numeric(sub["am_pathogenicity"], errors="coerce")
        p_am_fill = float(p_am_raw.mean()) if p_am_raw.notna().any() else 0.2
        am_prob_all = p_am_raw.to_numpy(np.float64)
        x_am_all = -np.log1p(-np.clip(p_am_raw.fillna(p_am_fill).to_numpy(np.float64), eps, 1.0 - eps))
        x_am_sp = np.where(np.isfinite(am_prob_all), -np.log1p(-np.clip(np.where(np.isfinite(am_prob_all), am_prob_all, eps), eps, 1.0 - eps)), 0.0)

        cons = sub["consequence"].astype(str).to_numpy()
        is_plof = np.isin(cons, list(plof_set)).astype(np.float64)
        X_all = np.column_stack([x_con_all, x_am_all, is_plof])

        y_all = sub["ac_case"].to_numpy(np.float64)
        c_all = sub["ac_ctrl"].to_numpy(np.float64)
        pdb_all = sub["pdb_filename"].fillna("").astype(str).to_numpy()
        uid_all = sub["uniprot_id"].fillna("").astype(str).to_numpy()
        aap_all = sub["aa_pos"].fillna(-1).to_numpy(np.int32)
        aac_all = sub["aa_change"].fillna("").astype(str).to_numpy()
        xyz_all = np.column_stack([sub["x3d"].to_numpy(np.float32), sub["y3d"].to_numpy(np.float32), sub["z3d"].to_numpy(np.float32)])
        pld_all = sub["plddt"].to_numpy(np.float32)
        bur_all = sub["burial"].to_numpy(np.float32)
        ppr_all = sub["pocket_prox"].to_numpy(np.float32)
        gene_ids = sub["gene_id"].astype(str).to_numpy()
        gene_names = sub["gene_name"].astype(str).to_numpy()

        packets = []
        idx_by_gene = pd.Series(np.arange(len(sub))).groupby(gene_ids, sort=False)
        for gid, idx_s in idx_by_gene:
            idx = idx_s.to_numpy(np.int64)
            if len(idx) < min_variants:
                continue
            gname = gene_names[idx[0]]
            u_vals = [u for u in uid_all[idx] if u]
            uid = u_vals[0] if u_vals else ""
            p_g = pdb_all[idx]
            g_pmap = {fn: pocket_cache[fn] for fn in (set(p_g) - {""}) if fn in pocket_cache}
            packets.append((
                gid, gname, uid, grp,
                y_all[idx], c_all[idx], is_m_all[idx], b_m_all[idx], w_m_all[idx], off_all[idx],
                X_all[idx], x_am_sp[idx], am_prob_all[idx],
                int(np.sum(is_plof[idx] > 0.5)), int(np.sum(is_m_all[idx])),
                p_g, aap_all[idx], aac_all[idx], xyz_all[idx], pld_all[idx], bur_all[idx], ppr_all[idx],
                g_pmap, per_prot_ifaces.get(uid), pae_cache.get(uid),
            ))

        cfg_d = {
            "prior_scales": cfg.prior_scales,
            "quat_prior_scales": QUAT_PRIOR_SCALES,
            "nuisance_intercept_sd": cfg.nuisance_intercept_sd,
            "gene_overdisp_trigger": cfg.gene_overdisp_trigger,
            "max_gene_rho": cfg.max_gene_rho,
            "min_gene_phi": cfg.min_gene_phi,
            "permute_3d": permute_3d,
            "perm_seed": perm_seed,
        }
        chunk_sz = max(1, (len(packets) + n_workers * 6 - 1) // (n_workers * 6))
        tasks = [(packets[i:i + chunk_sz], phi_c, tau0, cfg_d) for i in range(0, len(packets), chunk_sz)]
        if n_workers > 1 and len(tasks) > 1:
            ctx = mp.get_context("spawn")
            with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
                for g_res, i_res in ex.map(_worker_q_sbbmr, tasks):
                    all_genes.extend(g_res)
                    all_ifaces.extend(i_res)
        else:
            for tsk in tasks:
                g_res, i_res = _worker_q_sbbmr(tsk)
                all_genes.extend(g_res)
                all_ifaces.extend(i_res)

        cal_list.append({
            "group": grp, "n_genes": len(packets), "phi_c": round(phi_c, 4),
            "tau0": round(tau0, 5), "n_strata": int(n_strata), "elapsed_sec": round(time.time() - tg, 1),
        })
        print(f"  [q-sBBMR {grp}{' PERM' if permute_3d else ''}] {len(packets):,} genes in {time.time()-tg:.1f}s", flush=True)

    return pd.DataFrame(all_genes), pd.DataFrame(all_ifaces), cal_list


# =============================================================================
# QUANTITATIVE TRAIT ENGINE: EXACT CLOSED-FORM RANDOM-EFFECTS q-sBGMR-RE
# =============================================================================

def _worker_q_sbgmr_re(args):
    (chunk, tau0, cfg_d) = args
    prior_scales = cfg_d["prior_scales"]
    q_scales = cfg_d["quat_prior_scales"]
    gene_mad_trig = cfg_d["gene_mad_trigger"]
    use_re = cfg_d["use_spatial_re"]
    z_cap = cfg_d["spatial_z_cap"]
    permute_3d = cfg_d["permute_3d"]
    perm_seed = cfg_d["perm_seed"]

    tau_nuis = math.hypot(tau0, 0.25)
    ln10 = math.log(10.0)
    ln2 = math.log(2.0)
    ln3 = math.log(3.0)
    ln_s = math.log(len(prior_scales))
    ln_qs = math.log(len(q_scales))
    mid_idx = min(1, len(prior_scales) - 1)
    mid_scale = prior_scales[mid_idx]

    gene_out = []
    iface_out = []

    for pkt in chunk:
        (
            gid, gname, uid,
            b, w_raw, X_raw, x_am_sp, am_prob_raw,
            n_plof, n_mis, sum_mac,
            pdb_fns, aa_pos, aa_chg, xyz, plddt, burial, pocket_prox,
            g_pmap, q_info, pae_tuple,
        ) = pkt
        n = len(b)
        w_eff = w_raw
        if n >= 10:
            z_g = b * np.sqrt(w_raw)
            mad_z = float(np.median(np.abs(z_g - np.median(z_g))) * 1.4826)
            if mad_z > gene_mad_trig:
                w_eff = w_raw / (mad_z ** 2)
        W0 = float(np.sum(w_eff))
        if W0 <= 1e-12:
            continue

        ones = np.ones((n, 1), dtype=np.float64)
        Xc = X_raw - (w_eff @ X_raw) / W0

        lm00, _, _ = fit_gaussian_exact(b, w_eff, ones, np.array([tau0]))
        lm10_list = [fit_gaussian_exact(b, w_eff, ones, np.array([math.hypot(tau0, s)]))[0] for s in prior_scales]
        lm_m0 = float(logsumexp(lm10_list) - ln_s)
        lmb0, th_int0, _ = fit_gaussian_exact(b, w_eff, ones, np.array([tau_nuis]))

        act_m7 = [col for col in (0, 1, 2) if np.ptp(Xc[:, col]) > 1e-6]
        if permute_3d:
            if act_m7:
                Xm7 = np.hstack([ones, Xc[:, act_m7]])
                lm_func0, th_func0, _ = fit_gaussian_exact(b, w_eff, Xm7, np.array([tau_nuis] + [mid_scale] * len(act_m7)))
            else:
                lm_func0, th_func0 = lmb0, th_int0
            lm_bma = lm_func0
            lm_nonspatial = float(logsumexp([lm_m0, lm_bma]) - ln2)
            l10_bf_flat = (lm_nonspatial - lm00) / ln10
        else:
            lm_mods = []
            th_func0 = th_int0
            for m_name, cols in MOD_SPECS:
                act = [col for col in cols if np.ptp(Xc[:, col]) > 1e-6]
                if not act:
                    lm_mods.append(lmb0)
                    continue
                Xm = np.hstack([ones, Xc[:, act]])
                lms = []
                for idx_s, s in enumerate(prior_scales):
                    lm_v, th_v, _ = fit_gaussian_exact(b, w_eff, Xm, np.array([tau_nuis] + [s] * len(act)))
                    lms.append(lm_v)
                    if len(cols) == 3 and idx_s == mid_idx:
                        th_func0 = th_v.copy()
                lm_mods.append(float(logsumexp(lms) - ln_s))
            lm_bma = float(logsumexp(lm_mods) - math.log(len(lm_mods)))
            lm_nonspatial = float(logsumexp([lm_m0, lm_bma]) - ln2)
            l10_bf_flat = (lm_nonspatial - lm00) / ln10

        # DerSimonian-Laird random-effects variance + |z_RE| Winsorization (exact sBGMR-RE parity!)
        X_func_base0 = np.hstack([ones, Xc[:, act_m7]]) if act_m7 else ones
        prior_func_base = np.array([tau_nuis] + [mid_scale] * len(act_m7), dtype=np.float64)
        tau2_re = 0.0
        if use_re:
            r_m7 = b - X_func_base0 @ th_func0
            Q_m7 = float(np.sum(w_eff * (r_m7 ** 2)))
            df_m7 = max(n - X_func_base0.shape[1], 1)
            C_m7 = W0 - float(np.sum(w_eff ** 2)) / W0
            tau2_re = max(0.0, (Q_m7 - df_m7) / max(C_m7, 1e-12))
            w_sp = 1.0 / (1.0 / w_eff + tau2_re)
        else:
            w_sp = w_eff
        W_sp = float(np.sum(w_sp))

        if act_m7:
            Xc_sp = X_raw - (w_sp @ X_raw) / W_sp
            X_func_base = np.hstack([ones, Xc_sp[:, act_m7]])
            lm_func0_sp, th_func0_sp, _ = fit_gaussian_exact(b, w_sp, X_func_base, prior_func_base)
        else:
            X_func_base = ones
            lm_func0_sp, th_func0_sp, _ = fit_gaussian_exact(b, w_sp, ones, np.array([tau_nuis]))

        if z_cap > 0.0:
            mu_f0 = X_func_base @ th_func0_sp
            r_f0 = b - mu_f0
            lim = z_cap / np.sqrt(w_sp)
            b_sp = mu_f0 + np.clip(r_f0, -lim, lim)
            lm_func0_sp, th_func0_sp, _ = fit_gaussian_exact(b_sp, w_sp, X_func_base, prior_func_base)
        else:
            b_sp = b

        lmb0_sp, th_int_sp, _ = fit_gaussian_exact(b_sp, w_sp, ones, np.array([tau_nuis]))
        g_u0 = w_sp * (b_sp - th_int_sp[0])
        g_f0 = w_sp * (b_sp - X_func_base @ th_func0_sp) if act_m7 else g_u0

        # Permutation mode
        aa_use, xyz_use, pld_use, bur_use, ppr_use = aa_pos, xyz, plddt, burial, pocket_prox
        if permute_3d:
            rng = np.random.default_rng((abs(hash(f"{gid}_height")) + perm_seed * 1000003) % (2**32))
            mapped_idx = np.where((aa_pos >= 1) & np.isfinite(xyz[:, 0]))[0]
            if len(mapped_idx) >= 4:
                perm = rng.permutation(mapped_idx)
                aa_use = aa_pos.copy(); aa_use[mapped_idx] = aa_pos[perm]
                xyz_use = xyz.copy(); xyz_use[mapped_idx] = xyz[perm]
                pld_use = plddt.copy(); pld_use[mapped_idx] = plddt[perm]
                bur_use = burial.copy(); bur_use[mapped_idx] = burial[perm]
                ppr_use = pocket_prox.copy(); ppr_use[mapped_idx] = pocket_prox[perm]

        # ---- Step A: Exact Monomer 3D Pocket Baseline ----
        mono_bases, _, _ = build_gene_spatial_bases(pdb_fns, aa_use, xyz_use, pld_use, bur_use, ppr_use, g_pmap)
        n_mono = len(mono_bases)
        l10_mono_sp = 0.0; l10_mono_cond = 0.0; l10_mono_unif = l10_bf_flat
        has_mono_cond = False
        X_mono_base, prior_mono_base, lm_mono0, g_m0 = X_func_base, prior_func_base, lm_func0_sp, g_f0

        if n_mono >= 1:
            Psi_m_raw = np.column_stack(mono_bases)
            Psi_m_am = Psi_m_raw * x_am_sp[:, None]
            lnKm = math.log(n_mono)
            P_am_c = Psi_m_am - (w_sp @ Psi_m_am)[None, :] / W_sp
            P_rw_c = Psi_m_raw - (w_sp @ Psi_m_raw)[None, :] / W_sp
            dlm_mu_am, _, _ = _quad_laplace_screen(P_am_c, g_u0, w_sp, ones, np.array([1.0 / (tau_nuis ** 2)]), prior_scales)
            dlm_mu_rw, _, _ = _quad_laplace_screen(P_rw_c, g_u0, w_sp, ones, np.array([1.0 / (tau_nuis ** 2)]), prior_scales)
            if act_m7:
                dlm_mc_am, _, _ = _quad_laplace_screen(P_am_c, g_f0, w_sp, X_func_base, 1.0 / (prior_func_base ** 2), prior_scales)
                dlm_mc_rw, _, _ = _quad_laplace_screen(P_rw_c, g_f0, w_sp, X_func_base, 1.0 / (prior_func_base ** 2), prior_scales)
            else:
                dlm_mc_am, dlm_mc_rw = dlm_mu_am, dlm_mu_rw

            dlm_mu = float(logsumexp([logsumexp(dlm_mu_am) - lnKm, logsumexp(dlm_mu_rw) - lnKm]) - ln2)
            dlm_mc = float(logsumexp([logsumexp(dlm_mc_am) - lnKm, logsumexp(dlm_mc_rw) - lnKm]) - ln2)
            l10_mono_sp = dlm_mu / ln10
            l10_mono_cond = dlm_mc / ln10
            lm_m_joint = float(logsumexp([lm00 + dlm_mu, lmb0 + dlm_mu, lm_bma + dlm_mc]) - ln3)
            l10_mono_unif = (float(logsumexp([lm_nonspatial, lm_m_joint]) - ln2) - lm00) / ln10

            if max(l10_mono_sp, l10_mono_cond) >= 0.30:
                if float(np.max(dlm_mc_am)) >= float(np.max(dlm_mc_rw)):
                    psi_mc = P_am_c[:, int(np.argmax(dlm_mc_am))]
                else:
                    psi_mc = P_rw_c[:, int(np.argmax(dlm_mc_rw))]
                if float(np.ptp(psi_mc)) > 1e-6:
                    X_mono_base = np.column_stack([X_func_base, psi_mc])
                    prior_mono_base = np.append(prior_func_base, mid_scale)
                    lm_mono0, th_mono0, _ = fit_gaussian_exact(b_sp, w_sp, X_mono_base, prior_mono_base)
                    g_m0 = w_sp * (b_sp - X_mono_base @ th_mono0)
                    has_mono_cond = True

        # ---- Step B: Exact Closed-Form 4 Quaternary / Interface / PAE Channels ----
        q_dict = build_quaternary_and_pae_bases(aa_use, xyz_use, pld_use, q_info, pae_tuple)
        ch_eval = {}
        active_chs = []
        for ch_name in QUAT_CHANNELS:
            b_list, m_list = q_dict[ch_name]
            K = len(b_list)
            if K == 0:
                continue
            lnK = math.log(K)
            Psi_raw = np.column_stack(b_list)
            Psi_am = Psi_raw * x_am_sp[:, None]
            rmodes = {}
            for mtag, Pmat in (("AM", Psi_am), ("Raw", Psi_raw)):
                if float(np.ptp(Pmat)) < 1e-7:
                    rmodes[mtag] = (np.zeros(K), np.zeros(K), np.zeros(K), np.zeros(K), np.ones(K))
                    continue
                Pc = Pmat - (w_sp @ Pmat)[None, :] / W_sp
                du, gu, seu = _quad_laplace_screen(Pc, g_u0, w_sp, ones, np.array([1.0 / (tau_nuis ** 2)]), q_scales)
                dc, _, _ = _quad_laplace_screen(Pc, g_f0, w_sp, X_func_base, 1.0 / (prior_func_base ** 2), q_scales) if act_m7 else (du, gu, seu)
                dbm, _, _ = _quad_laplace_screen(Pc, g_m0, w_sp, X_mono_base, 1.0 / (prior_mono_base ** 2), q_scales) if has_mono_cond else (dc, gu, seu)
                rmodes[mtag] = (du, dc, dbm, gu, seu)

            du_am, dc_am, dbm_am, _, _ = rmodes["AM"]
            du_rw, dc_rw, dbm_rw, _, _ = rmodes["Raw"]
            dlm_u = float(logsumexp([logsumexp(du_am) - lnK, logsumexp(du_rw) - lnK]) - ln2)
            dlm_c = float(logsumexp([logsumexp(dc_am) - lnK, logsumexp(dc_rw) - lnK]) - ln2)
            dlm_bm = float(logsumexp([logsumexp(dbm_am) - lnK, logsumexp(dbm_rw) - lnK]) - ln2)
            wmode = "AM" if max(float(logsumexp(dbm_am)), float(logsumexp(dc_am))) >= max(float(logsumexp(dbm_rw)), float(logsumexp(dc_rw))) else "Raw"
            du_w, dc_w, dbm_w, gu_w, seu_w = rmodes[wmode]
            bk = int(np.argmax(dbm_w if dlm_bm >= dlm_c else dc_w))

            ch_eval[ch_name] = {
                "dlm_u": dlm_u, "dlm_c": dlm_c, "dlm_bm": dlm_bm,
                "l10_u": dlm_u / ln10, "l10_c": dlm_c / ln10, "l10_bm": dlm_bm / ln10,
                "win_mode": wmode, "best_k": bk, "K": K, "meta_list": m_list,
                "top_bf_u": float(du_w[bk] / ln10), "top_bf_c": float(dc_w[bk] / ln10), "top_bf_bm": float(dbm_w[bk] / ln10),
                "top_gamma": float(gu_w[bk]), "top_gamma_se": float(seu_w[bk]),
                "top_psi_raw": b_list[bk], "top_psi_eff": (Psi_am if wmode == "AM" else Psi_raw)[:, bk],
                "du_all": du_w, "gu_all": gu_w,
            }
            active_chs.append(ch_name)

        n_quat_cands = sum(len(q_dict[c][0]) for c in QUAT_CHANNELS)
        l10_q1_u = ch_eval["Q1_Hetero_PPI"]["l10_u"] if "Q1_Hetero_PPI" in ch_eval else 0.0
        l10_q1_c = ch_eval["Q1_Hetero_PPI"]["l10_c"] if "Q1_Hetero_PPI" in ch_eval else 0.0
        l10_q1_bm = ch_eval["Q1_Hetero_PPI"]["l10_bm"] if "Q1_Hetero_PPI" in ch_eval else 0.0

        l10_q2_u = ch_eval["Q2_Homomer_Assembly"]["l10_u"] if "Q2_Homomer_Assembly" in ch_eval else 0.0
        l10_q2_c = ch_eval["Q2_Homomer_Assembly"]["l10_c"] if "Q2_Homomer_Assembly" in ch_eval else 0.0
        l10_q2_bm = ch_eval["Q2_Homomer_Assembly"]["l10_bm"] if "Q2_Homomer_Assembly" in ch_eval else 0.0

        l10_q3_u = ch_eval["Q3_DNA_RNA"]["l10_u"] if "Q3_DNA_RNA" in ch_eval else 0.0
        l10_q3_c = ch_eval["Q3_DNA_RNA"]["l10_c"] if "Q3_DNA_RNA" in ch_eval else 0.0
        l10_q3_bm = ch_eval["Q3_DNA_RNA"]["l10_bm"] if "Q3_DNA_RNA" in ch_eval else 0.0

        l10_q4_u = ch_eval["Q4_PAE_Domain"]["l10_u"] if "Q4_PAE_Domain" in ch_eval else 0.0
        l10_q4_c = ch_eval["Q4_PAE_Domain"]["l10_c"] if "Q4_PAE_Domain" in ch_eval else 0.0
        l10_q4_bm = ch_eval["Q4_PAE_Domain"]["l10_bm"] if "Q4_PAE_Domain" in ch_eval else 0.0

        l10_q_sp = 0.0; l10_q_cond = 0.0; l10_q_bm = 0.0; l10_q_unif = l10_mono_unif
        l10_iface_cond = 0.0; l10_iface_bm = 0.0
        dom_ch = ""; top_meta: dict = {}; top_mode = ""
        top_bf_u = 0.0; top_bf_c = 0.0; top_bf_bm = 0.0; top_gamma = 0.0; top_gamma_se = 0.0
        top_n_enr = 0; top_lovo = float("nan"); top_var_str = ""

        if active_chs:
            lnC = math.log(len(active_chs))
            dlm_qu = float(logsumexp([ch_eval[k]["dlm_u"] for k in active_chs]) - lnC)
            dlm_qc = float(logsumexp([ch_eval[k]["dlm_c"] for k in active_chs]) - lnC)
            dlm_qbm = float(logsumexp([ch_eval[k]["dlm_bm"] for k in active_chs]) - lnC)
            l10_q_sp, l10_q_cond, l10_q_bm = dlm_qu / ln10, dlm_qc / ln10, dlm_qbm / ln10

            iface_chs = [k for k in ("Q1_Hetero_PPI", "Q2_Homomer_Assembly", "Q3_DNA_RNA") if k in ch_eval]
            if iface_chs:
                lnIC = math.log(len(iface_chs))
                l10_iface_cond = float((logsumexp([ch_eval[k]["dlm_c"] for k in iface_chs]) - lnIC) / ln10)
                l10_iface_bm = float((logsumexp([ch_eval[k]["dlm_bm"] for k in iface_chs]) - lnIC) / ln10)

            lm_q_joint = float(logsumexp([lm00 + dlm_qu, lmb0 + dlm_qu, lm_bma + dlm_qc]) - ln3)
            if n_mono >= 1:
                lm_mono_part = float(logsumexp([lm00 + l10_mono_sp * ln10, lmb0 + l10_mono_sp * ln10, lm_bma + l10_mono_cond * ln10]) - ln3)
                lm_struct_all = float(logsumexp([lm_mono_part, lm_q_joint]) - ln2)
            else:
                lm_struct_all = lm_q_joint
            l10_q_unif = (float(logsumexp([lm_nonspatial, lm_struct_all]) - ln2) - lm00) / ln10

            dom_ch = max(active_chs, key=lambda k: max(ch_eval[k]["l10_bm"], ch_eval[k]["l10_c"], ch_eval[k]["l10_u"]))
            ev_w = ch_eval[dom_ch]
            bk = ev_w["best_k"]
            top_meta = ev_w["meta_list"][bk]
            top_mode = ev_w["win_mode"]
            top_bf_u, top_bf_c, top_bf_bm = ev_w["top_bf_u"], ev_w["top_bf_c"], ev_w["top_bf_bm"]
            top_gamma, top_gamma_se = ev_w["top_gamma"], ev_w["top_gamma_se"]

            if not permute_3d:
                psi_r, psi_e = ev_w["top_psi_raw"], ev_w["top_psi_eff"]
                in_i = psi_r >= 0.45
                dir_s = 1.0 if top_gamma >= 0.0 else -1.0
                enr_sc = dir_s * b_sp * np.sqrt(w_sp) * psi_e
                top_n_enr = int(np.sum(in_i & (enr_sc > 0.0)))

                if max(l10_q_cond, l10_q_bm, l10_iface_cond, l10_q_unif, top_bf_c) >= 1.5:
                    in_idx = np.where(in_i)[0]
                    ord_v = in_idx[np.argsort(-enr_sc[in_idx])[:6]]
                    parts = []
                    for i in ord_v:
                        if not aa_chg[i]:
                            continue
                        zi = float(b[i] * math.sqrt(w_eff[i]))
                        parts.append(f"{aa_chg[i]}({b[i]:+.2f}SD,Z={zi:+.1f})")
                    top_var_str = "; ".join(parts)

                    if len(in_idx) >= 3:
                        drop_i = int(ord_v[0])
                        keep = np.ones(n, dtype=bool); keep[drop_i] = False
                        bk_v, wk_v, onesk = b_sp[keep], w_sp[keep], ones[keep]
                        psik = psi_e[keep]
                        psikc = psik - float(wk_v @ psik) / max(float(np.sum(wk_v)), 1e-12)
                        lmb0_k, _, _ = fit_gaussian_exact(bk_v, wk_v, onesk, np.array([tau_nuis]))
                        X_spk = np.column_stack([onesk[:, 0], psikc])
                        lms_k = [fit_gaussian_exact(bk_v, wk_v, X_spk, np.array([tau_nuis, s]))[0] for s in q_scales]
                        top_lovo = (float(logsumexp(lms_k) - ln_qs) - lmb0_k) / ln10

                    for cname_i in active_chs:
                        evi = ch_eval[cname_i]
                        mdi = evi["meta_list"][evi["best_k"]]
                        if max(evi["l10_c"], evi["l10_bm"], evi["l10_u"]) >= 1.2:
                            iface_out.append({
                                "gene_id": gid, "gene_name": gname, "uniprot_id": uid, "group": "Standing_Height",
                                "channel": cname_i, "kind": mdi.get("kind", ""),
                                "partner_acc": mdi.get("partner_acc", ""),
                                "partner_gene": mdi.get("partner_gene", ""),
                                "source": mdi.get("source", ""),
                                "pdbs": mdi.get("pdbs", ""),
                                "pDockQ": mdi.get("pDockQ"),
                                "n_iface_residues": mdi.get("n_iface_residues", 0),
                                "iface_span": mdi.get("iface_span", ""),
                                "bf_uncond": round(evi["l10_u"], 4),
                                "bf_cond_m7": round(evi["l10_c"], 4),
                                "bf_beyond_mono": round(evi["l10_bm"], 4),
                                "gamma": round(evi["top_gamma"], 4),
                                "mode": evi["win_mode"],
                            })

        pae_n_dom = int(pae_tuple[3]) if pae_tuple is not None else 0
        pae_art = float(pae_tuple[4]) if pae_tuple is not None else float("nan")
        gene_out.append({
            "gene_id": gid, "gene_name": gname, "uniprot_id": uid, "group": "Standing_Height",
            "n_variants": n, "n_plof": n_plof, "n_missense": n_mis, "sum_mac": sum_mac,
            "n_mono_pockets": n_mono, "n_quat_cands": n_quat_cands,
            "tau_re_gene": round(math.sqrt(tau2_re), 5),
            "has_hetero_ppi": "Q1_Hetero_PPI" in ch_eval,
            "has_homomer": "Q2_Homomer_Assembly" in ch_eval,
            "has_dna_rna": "Q3_DNA_RNA" in ch_eval,
            "has_pae": "Q4_PAE_Domain" in ch_eval,
            "pae_n_rigid_domains": pae_n_dom,
            "pae_frac_linker_art": round(pae_art, 4) if np.isfinite(pae_art) else float("nan"),
            "log10_BF_flat": round(float(l10_bf_flat), 5),
            "log10_BF_mono_spatial": round(float(l10_mono_sp), 5),
            "log10_BF_mono_cond": round(float(l10_mono_cond), 5),
            "log10_BF_mono_unified": round(float(l10_mono_unif), 5),
            "log10_BF_q1_hetero": round(float(l10_q1_u), 5),
            "log10_BF_q1_hetero_cond": round(float(l10_q1_c), 5),
            "log10_BF_q1_hetero_beyond_mono": round(float(l10_q1_bm), 5),
            "log10_BF_q2_homomer": round(float(l10_q2_u), 5),
            "log10_BF_q2_homomer_cond": round(float(l10_q2_c), 5),
            "log10_BF_q2_homomer_beyond_mono": round(float(l10_q2_bm), 5),
            "log10_BF_q3_dnarna": round(float(l10_q3_u), 5),
            "log10_BF_q3_dnarna_cond": round(float(l10_q3_c), 5),
            "log10_BF_q3_dnarna_beyond_mono": round(float(l10_q3_bm), 5),
            "log10_BF_q4_pae": round(float(l10_q4_u), 5),
            "log10_BF_q4_pae_cond": round(float(l10_q4_c), 5),
            "log10_BF_q4_pae_beyond_mono": round(float(l10_q4_bm), 5),
            "log10_BF_iface_cond": round(float(l10_iface_cond), 5),
            "log10_BF_iface_beyond_mono": round(float(l10_iface_bm), 5),
            "log10_BF_quat_spatial": round(float(l10_q_sp), 5),
            "log10_BF_quat_cond": round(float(l10_q_cond), 5),
            "log10_BF_quat_beyond_mono": round(float(l10_q_bm), 5),
            "log10_BF_quat_unified": round(float(l10_q_unif), 5),
            "delta_unif_quat_vs_mono": round(float(l10_q_unif - l10_mono_unif), 5),
            "delta_unif_quat_vs_flat": round(float(l10_q_unif - l10_bf_flat), 5),
            "dominant_channel": dom_ch,
            "top_iface_kind": top_meta.get("kind", ""),
            "top_partner_acc": top_meta.get("partner_acc", ""),
            "top_partner_gene": top_meta.get("partner_gene", ""),
            "top_iface_source": top_meta.get("source", ""),
            "top_iface_pdbs": top_meta.get("pdbs", ""),
            "top_iface_pdockq": top_meta.get("pDockQ"),
            "top_iface_n_res": int(top_meta.get("n_iface_residues", 0)) if top_meta else 0,
            "top_iface_span": top_meta.get("iface_span", ""),
            "top_subunit_class": top_meta.get("subunit_class", q_info.get("subunit_class", "") if q_info else ""),
            "top_iface_mode": top_mode,
            "top_iface_bf_u": round(float(top_bf_u), 4),
            "top_iface_bf_c": round(float(top_bf_c), 4),
            "top_iface_bf_bm": round(float(top_bf_bm), 4),
            "top_iface_gamma": round(float(top_gamma), 4),
            "top_iface_gamma_se": round(float(top_gamma_se), 4),
            "top_iface_direction": "Height-Increasing (+)" if top_gamma >= 0.0 else "Height-Decreasing (-)",
            "top_iface_lovo": round(float(top_lovo), 4) if np.isfinite(top_lovo) else float("nan"),
            "top_iface_n_enr": top_n_enr,
            "top_iface_variants": top_var_str,
        })

    return gene_out, iface_out


def run_quaternary_sbgmr_re(
    df_in: pd.DataFrame,
    per_prot_ifaces: Dict[str, dict],
    pae_cache: Dict[str, tuple],
    atlas_h5: str = ATLAS_H5_DEFAULT,
    pocket_cache: Optional[Dict[str, tuple]] = None,
    n_workers: int = 10,
    min_variants: int = 25,
    permute_3d: bool = False,
    perm_seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    t0 = time.time()
    cfg = BGMRConfig(min_variants=min_variants, n_workers=n_workers)
    plof_set = set(cfg.plof_consequences) | {"pLoF"}
    eps = cfg.clip_prob_eps

    df = df_in.reset_index(drop=True)
    if pocket_cache is None:
        needed = set(df["pdb_filename"].dropna().astype(str).unique()) - {""}
        pocket_cache = load_pocket_cache(atlas_h5, needed_pdbs=needed)

    b_adj, w_all, cal_info = calibrate_gaussian_cohort(df, cfg)
    tau0 = float(cal_info["tau0_null_sd"])

    p_con_raw = pd.to_numeric(df["prob_0"], errors="coerce")
    p_con_fill = float(p_con_raw.mean()) if p_con_raw.notna().any() else 0.1
    x_con_all = -np.log1p(-np.clip(p_con_raw.fillna(p_con_fill).to_numpy(np.float64), eps, 1.0 - eps))

    p_am_raw = pd.to_numeric(df["am_pathogenicity"], errors="coerce")
    p_am_fill = float(p_am_raw.mean()) if p_am_raw.notna().any() else 0.2
    am_prob_all = p_am_raw.to_numpy(np.float64)
    x_am_all = -np.log1p(-np.clip(p_am_raw.fillna(p_am_fill).to_numpy(np.float64), eps, 1.0 - eps))
    x_am_sp = np.where(np.isfinite(am_prob_all), -np.log1p(-np.clip(np.where(np.isfinite(am_prob_all), am_prob_all, eps), eps, 1.0 - eps)), 0.0)

    cons = df["consequence"].astype(str).to_numpy()
    is_plof = np.isin(cons, list(plof_set)).astype(np.float64)
    is_mis = (cons == "missense_variant").astype(np.float64)
    X_all = np.column_stack([x_con_all, x_am_all, is_plof])
    mac_all = pd.to_numeric(df["mac"], errors="coerce").fillna(1.0).to_numpy(np.float64)

    pdb_all = df["pdb_filename"].fillna("").astype(str).to_numpy()
    uid_all = df["uniprot_id"].fillna("").astype(str).to_numpy()
    aap_all = df["aa_pos"].fillna(-1).to_numpy(np.int32)
    aac_all = df["aa_change"].fillna("").astype(str).to_numpy()
    xyz_all = np.column_stack([df["x3d"].to_numpy(np.float32), df["y3d"].to_numpy(np.float32), df["z3d"].to_numpy(np.float32)])
    pld_all = df["plddt"].to_numpy(np.float32)
    bur_all = df["burial"].to_numpy(np.float32)
    ppr_all = df["pocket_prox"].to_numpy(np.float32)
    gene_ids = df["gene_id"].astype(str).to_numpy()
    gene_names = df["gene_name"].astype(str).to_numpy()

    packets = []
    idx_by_gene = pd.Series(np.arange(len(df))).groupby(gene_ids, sort=False)
    for gid, idx_s in idx_by_gene:
        idx = idx_s.to_numpy(np.int64)
        if len(idx) < min_variants:
            continue
        gname = gene_names[idx[0]]
        u_vals = [u for u in uid_all[idx] if u]
        uid = u_vals[0] if u_vals else ""
        p_g = pdb_all[idx]
        g_pmap = {fn: pocket_cache[fn] for fn in (set(p_g) - {""}) if fn in pocket_cache}
        packets.append((
            gid, gname, uid,
            b_adj[idx], w_all[idx], X_all[idx], x_am_sp[idx], am_prob_all[idx],
            int(np.sum(is_plof[idx] > 0.5)), int(np.sum(is_mis[idx] > 0.5)), int(np.sum(mac_all[idx])),
            p_g, aap_all[idx], aac_all[idx], xyz_all[idx], pld_all[idx], bur_all[idx], ppr_all[idx],
            g_pmap, per_prot_ifaces.get(uid), pae_cache.get(uid),
        ))

    cfg_d = {
        "prior_scales": cfg.prior_scales,
        "quat_prior_scales": QUAT_PRIOR_SCALES,
        "gene_mad_trigger": cfg.gene_mad_trigger,
        "use_spatial_re": True,
        "spatial_z_cap": 3.5,
        "permute_3d": permute_3d,
        "perm_seed": perm_seed,
    }
    chunk_sz = max(1, (len(packets) + n_workers * 6 - 1) // (n_workers * 6))
    tasks = [(packets[i:i + chunk_sz], tau0, cfg_d) for i in range(0, len(packets), chunk_sz)]
    all_genes, all_ifaces = [], []
    if n_workers > 1 and len(tasks) > 1:
        ctx = mp.get_context("fork")
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            for g_res, i_res in ex.map(_worker_q_sbgmr_re, tasks):
                all_genes.extend(g_res)
                all_ifaces.extend(i_res)
    else:
        for tsk in tasks:
            g_res, i_res = _worker_q_sbgmr_re(tsk)
            all_genes.extend(g_res)
            all_ifaces.extend(i_res)

    cal_out = dict(cal_info)
    cal_out["n_genes"] = len(packets)
    cal_out["elapsed_sec"] = round(time.time() - t0, 1)
    print(f"  [q-sBGMR-RE Height{' PERM' if permute_3d else ''}] {len(packets):,} genes in {cal_out['elapsed_sec']}s", flush=True)
    return pd.DataFrame(all_genes), pd.DataFrame(all_ifaces), cal_out
