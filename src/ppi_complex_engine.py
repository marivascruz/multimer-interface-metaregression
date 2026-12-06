"""
Cross-Gene Coupled Two-Protein PPI Interface Meta-Regression (`ppi-sBBMR` & `ppi-sBGMR-RE`).

Tests EVERY physically resolved heteromeric human protein-protein interaction (A <-> B)
across experimental PDB biological assemblies (PDBe-KB) and high-confidence AlphaFold-Multimer
human complexes (Burke et al. NSMB 2023, pDockQ >= 0.23):

  - Pools rare missense variants simultaneously on BOTH facing surfaces (A_iface U B_iface),
    strictly conditioning on BOTH genes' independent non-spatial baselines (M7_A, M7_B)
    AND separately on BOTH genes' winning monomer 3D pocket baselines (M7_A+mono_A*, M7_B+mono_B*).
  - Exact block-bordered-diagonal Schur complement identity:
      U_joint = U_A + U_B   (concordant complex disruption)
      U_opp   = U_A - U_B   (opposing agonist/inhibitor polarity in Standing Height)
      I_joint = I_A + I_B
    verified with exact joint digamma/trigamma Newton-Raphson on all suggestive case-control
    complexes (log10 BF >= 1.0) and algebraically exact for Standing Height Gaussian RE!
  - Reports exact Cross-Chain Synergy:
      delta_synergy = log10_BF_PPI - max(log10_BF_A_only, log10_BF_B_only)
    isolating complexes where BOTH binding partners genuinely contribute rare-variant signal
    across the exact same 3D binding interface!
  - Strictly calibrated via full-interactome independent interface permutation on both chains.
"""
from __future__ import annotations

import math
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.special import expit, logsumexp

sys.path.insert(0, "/Users/bonanza/.gemini/antigravity/scratch/betabinom-metaregression/src")
sys.path.insert(0, "/Users/bonanza/.gemini/antigravity/scratch/gaussian-metaregression/src")
sys.path.insert(0, "/Users/bonanza/.gemini/antigravity/scratch/spatial-metaregression/src")
sys.path.insert(0, "/Users/bonanza/.gemini/antigravity/scratch/multimer-interface-metaregression/src")

from bbmr.engine import BBMRConfig, calibrate_cohort, fit_gene_laplace, hybrid_bb_kernel
from bgmr.engine import BGMRConfig, calibrate_gaussian_cohort, fit_gaussian_exact
from spatial_metareg import ATLAS_H5_DEFAULT, PRIOR_SCALES, _quad_laplace_screen, build_gene_spatial_bases, load_pocket_cache
from quaternary_atlas_loader import compute_pae_gated_interface_proximity

PPI_PRIOR_SCALES: Tuple[float, ...] = (0.25, 0.50, 1.00)


def _schur_1d_ui(
    psi_c: np.ndarray,
    g0: np.ndarray,
    w0: np.ndarray,
    X_base: np.ndarray,
    prec_base: np.ndarray,
) -> Tuple[float, float]:
    """
    Exact 1D Schur complement score U and Fisher information I for scalar interface
    slope gamma orthogonalized against baseline design X_base (with diagonal prior prec_base).
    """
    U = float(np.dot(psi_c, g0))
    Xw = X_base * w0[:, None]
    Hbb = X_base.T @ Xw
    Hbb[np.diag_indices_from(Hbb)] += prec_base
    h_bg = Xw.T @ psi_c
    h_gg = float(np.dot(w0, psi_c * psi_c))
    try:
        sol = np.linalg.solve(Hbb, h_bg)
    except np.linalg.LinAlgError:
        sol = np.linalg.lstsq(Hbb, h_bg, rcond=None)[0]
    I_eff = max(1e-12, h_gg - float(np.dot(h_bg, sol)))
    return U, I_eff


def _bf_from_ui(U: float, I: float, scales: Tuple[float, ...]) -> Tuple[float, float, float]:
    """Exact Wakefield/Laplace log-BF averaged over prior scales, plus mid-scale gamma & SE."""
    ln_s = math.log(len(scales))
    lms = []
    mid_i = min(1, len(scales) - 1)
    gam_mid, se_mid = 0.0, 1.0
    for idx, s in enumerate(scales):
        inv_s2 = 1.0 / (s * s)
        prec = I + inv_s2
        lm = 0.5 * ((U * U) / prec - math.log(1.0 + (s * s) * I))
        lms.append(lm)
        if idx == mid_i:
            gam_mid = U / prec
            se_mid = 1.0 / math.sqrt(prec)
    return float(logsumexp(lms) - ln_s), float(gam_mid), float(se_mid)


def _exact_joint_bb_verify(
    geneA: dict,
    geneB: dict,
    psiA: np.ndarray,
    psiB: np.ndarray,
    use_mono_base: bool,
    scales: Tuple[float, ...],
    phi_c: float,
) -> Tuple[float, float, float]:
    """
    Exact full digamma/trigamma Newton-Raphson Laplace marginal likelihood on the stacked
    two-gene dataset [V_A; V_B] with separate block-diagonal baselines [X_A, 0; 0, X_B]
    and a single shared cross-chain interface parameter gamma!
    """
    XA = geneA["X_mono"] if (use_mono_base and geneA["has_mono"]) else geneA["X_m7"]
    XB = geneB["X_mono"] if (use_mono_base and geneB["has_mono"]) else geneB["X_m7"]
    prA = geneA["pr_mono"] if (use_mono_base and geneA["has_mono"]) else geneA["pr_m7"]
    prB = geneB["pr_mono"] if (use_mono_base and geneB["has_mono"]) else geneB["pr_m7"]
    lm0_sum = (geneA["lm_mono"] if (use_mono_base and geneA["has_mono"]) else geneA["lm_m7"]) + \
              (geneB["lm_mono"] if (use_mono_base and geneB["has_mono"]) else geneB["lm_m7"])
    thA0 = geneA["th_mono"] if (use_mono_base and geneA["has_mono"]) else geneA["th_m7"]
    thB0 = geneB["th_mono"] if (use_mono_base and geneB["has_mono"]) else geneB["th_m7"]

    nA, pA = XA.shape
    nB, pB = XB.shape
    X_blk = np.zeros((nA + nB, pA + pB + 1), dtype=np.float64)
    X_blk[:nA, :pA] = XA
    X_blk[nA:, pA:pA + pB] = XB
    X_blk[:nA, -1] = psiA
    X_blk[nA:, -1] = psiB

    y = np.concatenate([geneA["y"], geneB["y"]])
    c = np.concatenate([geneA["c"], geneB["c"]])
    is_m = np.concatenate([geneA["is_m"], geneB["is_m"]])
    b_m = np.concatenate([geneA["b_m"], geneB["b_m"]])
    w_m = np.concatenate([geneA["w_m"], geneB["w_m"]])
    m1_fb = np.concatenate([geneA["m1_fb"], geneB["m1_fb"]])
    ge2_fb = np.concatenate([geneA["ge2_fb"], geneB["ge2_fb"]])
    off = np.concatenate([geneA["off"], geneB["off"]])
    phi_use = min(geneA["phi_g"], geneB["phi_g"], phi_c)

    th_init = np.concatenate([thA0, thB0, np.array([0.0])])
    lms = []
    mid_i = min(1, len(scales) - 1)
    gam_m, se_m = 0.0, 1.0
    th_cur = th_init
    for idx, s in enumerate(scales):
        pr_full = np.concatenate([prA, prB, np.array([s])])
        lm_v, th_cur, se_cur = fit_gene_laplace(
            y, c, is_m, b_m, w_m, m1_fb, ge2_fb, off, X_blk, pr_full, phi_use, th_cur
        )
        lms.append(lm_v)
        if idx == mid_i:
            gam_m = float(th_cur[-1])
            se_m = float(se_cur[-1])
    dlm = float(logsumexp(lms) - math.log(len(scales))) - lm0_sum
    return dlm, gam_m, se_m


def _precompute_gene_baselines_bb(
    sub: pd.DataFrame,
    needed_uids: set,
    pocket_cache: Dict[str, tuple],
    cfg: BBMRConfig,
) -> Tuple[Dict[str, dict], float, float]:
    """Precompute exact M7 and [M7 + top monomer pocket] baselines for all PPI-participating genes."""
    eps = cfg.clip_prob_eps
    plof_set = set(cfg.plof_consequences) | {"pLoF"}
    is_m_all, b_m_all, w_m_all, off_all, _, phi_c, tau0, _ = calibrate_cohort(sub, cfg)
    phi_c, tau0 = float(phi_c), float(tau0)
    tau_nuis = max(tau0, cfg.nuisance_intercept_sd)
    mid_scale = cfg.prior_scales[min(1, len(cfg.prior_scales) - 1)]

    p_con_raw = pd.to_numeric(sub["prob_0"], errors="coerce")
    x_con_all = -np.log1p(-np.clip(p_con_raw.fillna(float(p_con_raw.mean()) if p_con_raw.notna().any() else 0.1).to_numpy(np.float64), eps, 1.0 - eps))
    p_am_raw = pd.to_numeric(sub["am_pathogenicity"], errors="coerce")
    am_prob_all = p_am_raw.to_numpy(np.float64)
    x_am_all = -np.log1p(-np.clip(p_am_raw.fillna(float(p_am_raw.mean()) if p_am_raw.notna().any() else 0.2).to_numpy(np.float64), eps, 1.0 - eps))
    x_am_sp = np.where(np.isfinite(am_prob_all), -np.log1p(-np.clip(np.where(np.isfinite(am_prob_all), am_prob_all, eps), eps, 1.0 - eps)), 0.0)
    is_plof = np.isin(sub["consequence"].astype(str).to_numpy(), list(plof_set)).astype(np.float64)
    X_all = np.column_stack([x_con_all, x_am_all, is_plof])

    y_all = sub["ac_case"].to_numpy(np.float64)
    c_all = sub["ac_ctrl"].to_numpy(np.float64)
    uid_all = sub["uniprot_id"].fillna("").astype(str).to_numpy()
    pdb_all = sub["pdb_filename"].fillna("").astype(str).to_numpy()
    aap_all = sub["aa_pos"].fillna(-1).to_numpy(np.int32)
    aac_all = sub["aa_change"].fillna("").astype(str).to_numpy()
    xyz_all = np.column_stack([sub["x3d"].to_numpy(np.float32), sub["y3d"].to_numpy(np.float32), sub["z3d"].to_numpy(np.float32)])
    pld_all = sub["plddt"].to_numpy(np.float32)
    bur_all = sub["burial"].to_numpy(np.float32)
    ppr_all = sub["pocket_prox"].to_numpy(np.float32)
    gene_names = sub["gene_name"].astype(str).to_numpy()
    gene_ids = sub["gene_id"].astype(str).to_numpy()

    gmap: Dict[str, dict] = {}
    mask_u = np.isin(uid_all, list(needed_uids))
    sub_idx = np.where(mask_u)[0]
    for uid, idx_s in pd.Series(sub_idx).groupby(uid_all[sub_idx], sort=False):
        idx = idx_s.to_numpy(np.int64)
        if len(idx) < 12:
            continue
        y, c = y_all[idx], c_all[idx]
        m = y + c
        is_m, b_m, w_m, off = is_m_all[idx], b_m_all[idx], w_m_all[idx], off_all[idx]
        m1_fb = (~is_m) & (m == 1.0)
        ge2_fb = (~is_m) & (m >= 2.0)
        w0 = np.where(is_m, w_m, m * expit(off) * (1.0 - expit(off)))
        W0 = float(np.sum(w0))
        if W0 <= 1e-12:
            continue

        phi_g = phi_c
        q_ge2 = (~is_m) & (m >= 2.0)
        if np.sum(q_ge2) >= 5:
            r_m = y - m * expit(off)
            v_exp = np.where(is_m, 1.0 / np.maximum(w_m, 1e-12), m * expit(off) * (1.0 - expit(off)))
            chi2_ge2 = float(np.sum((r_m[q_ge2] ** 2) / np.maximum(v_exp[q_ge2], 1e-12)))
            df_ge2 = int(np.sum(q_ge2))
            if chi2_ge2 / max(df_ge2, 1) > cfg.gene_overdisp_trigger:
                rho_est = min(cfg.max_gene_rho, max(0.0, (chi2_ge2 / df_ge2 - 1.0) / max(float(np.mean(m[q_ge2] - 1.0)), 1.0)))
                if rho_est > 1e-4:
                    phi_g = max(cfg.min_gene_phi, min(phi_c, (1.0 - rho_est) / rho_est))

        n = len(y)
        ones = np.ones((n, 1), dtype=np.float64)
        Xc = X_all[idx] - (w0 @ X_all[idx]) / W0
        act = [col for col in (0, 1, 2) if np.ptp(Xc[:, col]) > 1e-6]
        X_m7 = np.hstack([ones, Xc[:, act]]) if act else ones
        pr_m7 = np.array([tau_nuis] + [mid_scale] * len(act), dtype=np.float64)
        lm_m7, th_m7, _ = fit_gene_laplace(y, c, is_m, b_m, w_m, m1_fb, ge2_fb, off, X_m7, pr_m7, phi_g)
        _, g_m7, w_m7 = hybrid_bb_kernel(y, c, is_m, b_m, w_m, m1_fb, ge2_fb, off, X_m7 @ th_m7, phi_g)

        # Monomer top pocket conditioning baseline
        p_g = pdb_all[idx]
        g_pmap = {fn: pocket_cache[fn] for fn in (set(p_g) - {""}) if fn in pocket_cache}
        mbases, _, _ = build_gene_spatial_bases(p_g, aap_all[idx], xyz_all[idx], pld_all[idx], bur_all[idx], ppr_all[idx], g_pmap)
        has_mono = False
        X_mono, pr_mono, lm_mono, th_mono, g_mono, w_mono = X_m7, pr_m7, lm_m7, th_m7, g_m7, w_m7
        if mbases:
            Pm = np.column_stack(mbases) * x_am_sp[idx][:, None]
            Pmc = Pm - (w0 @ Pm)[None, :] / W0
            dlm_m, _, _ = _quad_laplace_screen(Pmc, g_m7, w_m7, X_m7, 1.0 / (pr_m7 ** 2), cfg.prior_scales)
            best_m = int(np.argmax(dlm_m))
            if float(dlm_m[best_m]) >= 0.30 * math.log(10.0) and float(np.ptp(Pmc[:, best_m])) > 1e-6:
                X_mono = np.column_stack([X_m7, Pmc[:, best_m]])
                pr_mono = np.append(pr_m7, mid_scale)
                lm_mono, th_mono, _ = fit_gene_laplace(y, c, is_m, b_m, w_m, m1_fb, ge2_fb, off, X_mono, pr_mono, phi_g, np.append(th_m7, 0.0))
                _, g_mono, w_mono = hybrid_bb_kernel(y, c, is_m, b_m, w_m, m1_fb, ge2_fb, off, X_mono @ th_mono, phi_g)
                has_mono = True

        gmap[uid] = {
            "gene_id": gene_ids[idx[0]], "gene_name": gene_names[idx[0]], "uniprot_id": uid,
            "y": y, "c": c, "is_m": is_m, "b_m": b_m, "w_m": w_m, "m1_fb": m1_fb, "ge2_fb": ge2_fb, "off": off,
            "w0": w0, "W0": W0, "phi_g": phi_g, "x_am_sp": x_am_sp[idx], "am_prob": am_prob_all[idx],
            "aa_pos": aap_all[idx], "aa_chg": aac_all[idx], "xyz": xyz_all[idx],
            "X_m7": X_m7, "pr_m7": pr_m7, "lm_m7": lm_m7, "th_m7": th_m7, "g_m7": g_m7, "w_m7": w_m7,
            "has_mono": has_mono, "X_mono": X_mono, "pr_mono": pr_mono, "lm_mono": lm_mono, "th_mono": th_mono, "g_mono": g_mono, "w_mono": w_mono,
        }
    return gmap, phi_c, tau0


def run_ppi_complex_sbbmr(
    df_in: pd.DataFrame,
    ppi_pairs: List[dict],
    pae_cache: Dict[str, tuple],
    pocket_cache: Dict[str, tuple],
    permute_iface: bool = False,
    perm_seed: int = 101,
    cached_gmaps: Optional[Dict[str, tuple]] = None,
) -> Tuple[pd.DataFrame, Dict[str, tuple]]:
    """Run coupled cross-gene PPI interface meta-regression across all resolved heteromeric pairs.
    Returns (DataFrame, cached_gmaps) so permutation null reuses exact baselines with zero redundant work!"""
    t0 = time.time()
    cfg = BBMRConfig(min_variants=12, n_workers=1)
    df = df_in[(df_in["ac_case"] + df_in["ac_ctrl"]) >= 1].copy().reset_index(drop=True)
    if "group" not in df.columns:
        df["group"] = "all"
    if "beta_hybrid" in df.columns and "beta" not in df.columns:
        df["beta"] = df["beta_hybrid"]
    if "var_hybrid" in df.columns and "var_beta" not in df.columns:
        df["var_beta"] = df["var_hybrid"]

    needed_uids = {p["id1"] for p in ppi_pairs} | {p["id2"] for p in ppi_pairs}
    ln10 = math.log(10.0)
    ln2 = math.log(2.0)
    rows_out = []
    if cached_gmaps is None:
        cached_gmaps = {}

    for grp in pd.unique(df["group"].astype(str)):
        tg = time.time()
        if grp in cached_gmaps:
            gmap, phi_c = cached_gmaps[grp]
        else:
            sub = df[df["group"].astype(str) == grp].reset_index(drop=True)
            gmap, phi_c, _ = _precompute_gene_baselines_bb(sub, needed_uids, pocket_cache, cfg)
            cached_gmaps[grp] = (gmap, phi_c)
        rng = np.random.default_rng(perm_seed + abs(hash(grp)) % 100000)

        # Precompute per-(uid, pair_res_hash) interface proximities fast!
        n_tested = 0
        for pr in ppi_pairs:
            u1, u2 = pr["id1"], pr["id2"]
            if u1 not in gmap or u2 not in gmap:
                continue
            gA, gB = gmap[u1], gmap[u2]
            aaA, xyzA = gA["aa_pos"], gA["xyz"]
            aaB, xyzB = gB["aa_pos"], gB["xyz"]

            if permute_iface:
                mA = np.where((aaA >= 1) & np.isfinite(xyzA[:, 0]))[0]
                mB = np.where((aaB >= 1) & np.isfinite(xyzB[:, 0]))[0]
                if len(mA) < 4 or len(mB) < 4:
                    continue
                pA = rng.permutation(mA); pB = rng.permutation(mB)
                aaA = aaA.copy(); aaA[mA] = aaA[pA]; xyzA = xyzA.copy(); xyzA[mA] = xyzA[pA]
                aaB = aaB.copy(); aaB[mB] = aaB[pB]; xyzB = xyzB.copy(); xyzB[mB] = xyzB[pB]

            # Fast pre-check before PAE proximity: must have at least 1 direct or near residue
            psiA_raw = compute_pae_gated_interface_proximity(aaA, xyzA, pr["res1"], pae_cache.get(u1))
            n_ifA = int(np.sum(psiA_raw >= 0.45))
            if n_ifA < 2:
                continue
            psiB_raw = compute_pae_gated_interface_proximity(aaB, xyzB, pr["res2"], pae_cache.get(u2))
            n_ifB = int(np.sum(psiB_raw >= 0.45))
            if n_ifB < 2 or (n_ifA + n_ifB) < 5:
                continue
            n_tested += 1

            # Evaluate BOTH AM-weighted and Raw facing-surface disruption
            best_rec = None
            mode_dlm_m7 = []
            mode_dlm_bm = []
            mode_dlm_A = []
            mode_dlm_B = []

            for mtag, pA_use, pB_use in (
                ("AM", psiA_raw * gA["x_am_sp"], psiB_raw * gB["x_am_sp"]),
                ("Raw", psiA_raw, psiB_raw),
            ):
                pA_c = pA_use - float(gA["w0"] @ pA_use) / gA["W0"]
                pB_c = pB_use - float(gB["w0"] @ pB_use) / gB["W0"]
                if float(np.ptp(pA_c)) < 1e-6 or float(np.ptp(pB_c)) < 1e-6:
                    mode_dlm_m7.append(0.0); mode_dlm_bm.append(0.0); mode_dlm_A.append(0.0); mode_dlm_B.append(0.0)
                    continue

                UA_m7, IA_m7 = _schur_1d_ui(pA_c, gA["g_m7"], gA["w_m7"], gA["X_m7"], 1.0 / (gA["pr_m7"] ** 2))
                UB_m7, IB_m7 = _schur_1d_ui(pB_c, gB["g_m7"], gB["w_m7"], gB["X_m7"], 1.0 / (gB["pr_m7"] ** 2))
                dlm_A, gamA, _ = _bf_from_ui(UA_m7, IA_m7, PPI_PRIOR_SCALES)
                dlm_B, gamB, _ = _bf_from_ui(UB_m7, IB_m7, PPI_PRIOR_SCALES)
                dlm_J, gamJ, seJ = _bf_from_ui(UA_m7 + UB_m7, IA_m7 + IB_m7, PPI_PRIOR_SCALES)

                UA_bm, IA_bm = _schur_1d_ui(pA_c, gA["g_mono"], gA["w_mono"], gA["X_mono"], 1.0 / (gA["pr_mono"] ** 2))
                UB_bm, IB_bm = _schur_1d_ui(pB_c, gB["g_mono"], gB["w_mono"], gB["X_mono"], 1.0 / (gB["pr_mono"] ** 2))
                dlm_J_bm, _, _ = _bf_from_ui(UA_bm + UB_bm, IA_bm + IB_bm, PPI_PRIOR_SCALES)

                # Exact full digamma/trigamma Newton-Raphson verification whenever screen >= 0.90!
                if dlm_J >= 0.90 * ln10:
                    dlm_J, gamJ, seJ = _exact_joint_bb_verify(gA, gB, pA_c, pB_c, False, PPI_PRIOR_SCALES, phi_c)
                if dlm_J_bm >= 0.90 * ln10:
                    dlm_J_bm, _, _ = _exact_joint_bb_verify(gA, gB, pA_c, pB_c, True, PPI_PRIOR_SCALES, phi_c)

                mode_dlm_m7.append(dlm_J); mode_dlm_bm.append(dlm_J_bm)
                mode_dlm_A.append(dlm_A); mode_dlm_B.append(dlm_B)

                zA = UA_m7 / math.sqrt(IA_m7)
                zB = UB_m7 / math.sqrt(IB_m7)
                cand = (dlm_J, dlm_J_bm, dlm_A, dlm_B, gamJ, seJ, zA, zB, mtag, pA_use, pB_use)
                if best_rec is None or cand[0] > best_rec[0]:
                    best_rec = cand

            if best_rec is None:
                continue
            l10_ppi_m7 = float((logsumexp(mode_dlm_m7) - ln2) / ln10)
            l10_ppi_bm = float((logsumexp(mode_dlm_bm) - ln2) / ln10)
            l10_A = float((logsumexp(mode_dlm_A) - ln2) / ln10)
            l10_B = float((logsumexp(mode_dlm_B) - ln2) / ln10)
            synergy = l10_ppi_m7 - max(l10_A, l10_B)
            _, _, _, _, gamJ, seJ, zA, zB, win_m, pA_e, pB_e = best_rec
            both_concordant = (zA * zB > 0.0) and (abs(zA) >= 1.2) and (abs(zB) >= 1.2)

            # Collect top driving mutations on BOTH sides of the interface for notable complexes
            varA_str = ""; varB_str = ""
            yA_if = int(np.sum(gA["y"][psiA_raw >= 0.45])); cA_if = int(np.sum(gA["c"][psiA_raw >= 0.45]))
            yB_if = int(np.sum(gB["y"][psiB_raw >= 0.45])); cB_if = int(np.sum(gB["c"][psiB_raw >= 0.45]))
            if (not permute_iface) and max(l10_ppi_m7, l10_ppi_bm) >= 1.2:
                dir_s = 1.0 if gamJ >= 0.0 else -1.0
                for gX, psiR, psiE, target in ((gA, psiA_raw, pA_e, "A"), (gB, psiB_raw, pB_e, "B")):
                    in_i = np.where(psiR >= 0.45)[0]
                    sc = dir_s * (gX["y"] - (gX["y"] + gX["c"]) * expit(gX["off"])) * psiE
                    top_i = in_i[np.argsort(-sc[in_i])[:4]]
                    s_txt = "; ".join(f"{gX['aa_chg'][i]}({int(gX['y'][i])}:{int(gX['c'][i])})" for i in top_i if gX["aa_chg"][i])
                    if target == "A":
                        varA_str = s_txt
                    else:
                        varB_str = s_txt

            rows_out.append({
                "group": grp,
                "complex_id": f"{gA['gene_name']}__{gB['gene_name']}",
                "gene1": gA["gene_name"], "gene2": gB["gene_name"],
                "uniprot1": u1, "uniprot2": u2,
                "source": pr["source"], "pdbs": ",".join(pr.get("pdbs", [])[:3]),
                "pDockQ": pr.get("pDockQ"),
                "n_iface_res_1": len(pr["res1"]), "n_iface_res_2": len(pr["res2"]),
                "n_iface_vars_1": n_ifA, "n_iface_vars_2": n_ifB,
                "sum_y1": yA_if, "sum_c1": cA_if, "sum_y2": yB_if, "sum_c2": cB_if,
                "log10_BF_ppi_cond_m7": round(l10_ppi_m7, 5),
                "log10_BF_ppi_beyond_mono": round(l10_ppi_bm, 5),
                "log10_BF_chain1_only": round(l10_A, 5),
                "log10_BF_chain2_only": round(l10_B, 5),
                "delta_synergy_log10BF": round(synergy, 5),
                "z_chain1": round(zA, 3), "z_chain2": round(zB, 3),
                "both_chains_concordant": bool(both_concordant),
                "gamma_ppi": round(gamJ, 4), "gamma_ppi_se": round(seJ, 4),
                "direction": "Risk (+)" if gamJ >= 0.0 else "Protective (-)",
                "win_mode": win_m,
                "top_vars_1": varA_str, "top_vars_2": varB_str,
            })

        print(f"  [ppi-sBBMR {grp}{' PERM' if permute_iface else ''}] tested {n_tested:,} heteromeric PPI complexes in {time.time()-tg:.1f}s", flush=True)

    return pd.DataFrame(rows_out), cached_gmaps


def run_ppi_complex_sbgmr_re(
    df_in: pd.DataFrame,
    ppi_pairs: List[dict],
    pae_cache: Dict[str, tuple],
    pocket_cache: Dict[str, tuple],
    permute_iface: bool = False,
    perm_seed: int = 101,
) -> pd.DataFrame:
    """Exact closed-form DerSimonian-Laird random-effects cross-gene PPI interface meta-regression for Standing Height."""
    t0 = time.time()
    cfg = BGMRConfig(min_variants=12, n_workers=1)
    eps = cfg.clip_prob_eps
    plof_set = set(cfg.plof_consequences) | {"pLoF"}
    df = df_in.reset_index(drop=True)

    b_adj, w_all, cal_info = calibrate_gaussian_cohort(df, cfg)
    tau0 = float(cal_info["tau0_null_sd"])
    tau_nuis = math.hypot(tau0, 0.25)
    mid_scale = cfg.prior_scales[min(1, len(cfg.prior_scales) - 1)]
    gene_mad_trig = cfg.gene_mad_trigger

    p_con_raw = pd.to_numeric(df["prob_0"], errors="coerce")
    x_con_all = -np.log1p(-np.clip(p_con_raw.fillna(float(p_con_raw.mean()) if p_con_raw.notna().any() else 0.1).to_numpy(np.float64), eps, 1.0 - eps))
    p_am_raw = pd.to_numeric(df["am_pathogenicity"], errors="coerce")
    am_prob_all = p_am_raw.to_numpy(np.float64)
    x_am_all = -np.log1p(-np.clip(p_am_raw.fillna(float(p_am_raw.mean()) if p_am_raw.notna().any() else 0.2).to_numpy(np.float64), eps, 1.0 - eps))
    x_am_sp = np.where(np.isfinite(am_prob_all), -np.log1p(-np.clip(np.where(np.isfinite(am_prob_all), am_prob_all, eps), eps, 1.0 - eps)), 0.0)
    is_plof = np.isin(df["consequence"].astype(str).to_numpy(), list(plof_set)).astype(np.float64)
    X_all = np.column_stack([x_con_all, x_am_all, is_plof])

    uid_all = df["uniprot_id"].fillna("").astype(str).to_numpy()
    pdb_all = df["pdb_filename"].fillna("").astype(str).to_numpy()
    aap_all = df["aa_pos"].fillna(-1).to_numpy(np.int32)
    aac_all = df["aa_change"].fillna("").astype(str).to_numpy()
    xyz_all = np.column_stack([df["x3d"].to_numpy(np.float32), df["y3d"].to_numpy(np.float32), df["z3d"].to_numpy(np.float32)])
    pld_all = df["plddt"].to_numpy(np.float32)
    bur_all = df["burial"].to_numpy(np.float32)
    ppr_all = df["pocket_prox"].to_numpy(np.float32)
    gene_names = df["gene_name"].astype(str).to_numpy()

    needed_uids = {p["id1"] for p in ppi_pairs} | {p["id2"] for p in ppi_pairs}
    gmap: Dict[str, dict] = {}
    sub_idx = np.where(np.isin(uid_all, list(needed_uids)))[0]
    for uid, idx_s in pd.Series(sub_idx).groupby(uid_all[sub_idx], sort=False):
        idx = idx_s.to_numpy(np.int64)
        if len(idx) < 12:
            continue
        b, w_raw = b_adj[idx], w_all[idx]
        w_eff = w_raw
        if len(b) >= 10:
            z_g = b * np.sqrt(w_raw)
            mad_z = float(np.median(np.abs(z_g - np.median(z_g))) * 1.4826)
            if mad_z > gene_mad_trig:
                w_eff = w_raw / (mad_z ** 2)
        W0 = float(np.sum(w_eff))
        if W0 <= 1e-12:
            continue
        n = len(b)
        ones = np.ones((n, 1), dtype=np.float64)
        Xc = X_all[idx] - (w_eff @ X_all[idx]) / W0
        act = [col for col in (0, 1, 2) if np.ptp(Xc[:, col]) > 1e-6]
        X_m7_0 = np.hstack([ones, Xc[:, act]]) if act else ones
        pr_m7 = np.array([tau_nuis] + [mid_scale] * len(act), dtype=np.float64)
        _, th_m7_0, _ = fit_gaussian_exact(b, w_eff, X_m7_0, pr_m7)
        r_m7 = b - X_m7_0 @ th_m7_0
        Q_m7 = float(np.sum(w_eff * (r_m7 ** 2)))
        C_m7 = W0 - float(np.sum(w_eff ** 2)) / W0
        tau2_re = max(0.0, (Q_m7 - max(n - X_m7_0.shape[1], 1)) / max(C_m7, 1e-12))
        w_sp = 1.0 / (1.0 / w_eff + tau2_re)
        W_sp = float(np.sum(w_sp))

        Xc_sp = X_all[idx] - (w_sp @ X_all[idx]) / W_sp
        X_m7 = np.hstack([ones, Xc_sp[:, act]]) if act else ones
        _, th_m7, _ = fit_gaussian_exact(b, w_sp, X_m7, pr_m7)
        mu_f0 = X_m7 @ th_m7
        lim = 3.5 / np.sqrt(w_sp)
        b_sp = mu_f0 + np.clip(b - mu_f0, -lim, lim)
        lm_m7, th_m7, _ = fit_gaussian_exact(b_sp, w_sp, X_m7, pr_m7)
        g_m7 = w_sp * (b_sp - X_m7 @ th_m7)

        p_g = pdb_all[idx]
        g_pmap = {fn: pocket_cache[fn] for fn in (set(p_g) - {""}) if fn in pocket_cache}
        mbases, _, _ = build_gene_spatial_bases(p_g, aap_all[idx], xyz_all[idx], pld_all[idx], bur_all[idx], ppr_all[idx], g_pmap)
        X_mono, pr_mono, g_mono = X_m7, pr_m7, g_m7
        if mbases:
            Pm = np.column_stack(mbases) * x_am_sp[idx][:, None]
            Pmc = Pm - (w_sp @ Pm)[None, :] / W_sp
            dlm_m, _, _ = _quad_laplace_screen(Pmc, g_m7, w_sp, X_m7, 1.0 / (pr_m7 ** 2), cfg.prior_scales)
            best_m = int(np.argmax(dlm_m))
            if float(dlm_m[best_m]) >= 0.30 * math.log(10.0) and float(np.ptp(Pmc[:, best_m])) > 1e-6:
                X_mono = np.column_stack([X_m7, Pmc[:, best_m]])
                pr_mono = np.append(pr_m7, mid_scale)
                _, th_mo, _ = fit_gaussian_exact(b_sp, w_sp, X_mono, pr_mono)
                g_mono = w_sp * (b_sp - X_mono @ th_mo)

        gmap[uid] = {
            "gene_name": gene_names[idx[0]], "uniprot_id": uid,
            "b": b, "b_sp": b_sp, "w_eff": w_eff, "w_sp": w_sp, "W_sp": W_sp,
            "x_am_sp": x_am_sp[idx], "aa_pos": aap_all[idx], "aa_chg": aac_all[idx], "xyz": xyz_all[idx],
            "X_m7": X_m7, "pr_m7": pr_m7, "g_m7": g_m7,
            "X_mono": X_mono, "pr_mono": pr_mono, "g_mono": g_mono,
        }

    ln10 = math.log(10.0)
    ln4 = math.log(4.0)  # 2 modes (AM/Raw) x 2 polarities (concordant/opposing)
    ln2 = math.log(2.0)
    rng = np.random.default_rng(perm_seed + 99991)
    rows_out = []
    n_tested = 0

    for pr in ppi_pairs:
        u1, u2 = pr["id1"], pr["id2"]
        if u1 not in gmap or u2 not in gmap:
            continue
        gA, gB = gmap[u1], gmap[u2]
        aaA, xyzA = gA["aa_pos"], gA["xyz"]
        aaB, xyzB = gB["aa_pos"], gB["xyz"]

        if permute_iface:
            mA = np.where((aaA >= 1) & np.isfinite(xyzA[:, 0]))[0]
            mB = np.where((aaB >= 1) & np.isfinite(xyzB[:, 0]))[0]
            if len(mA) < 4 or len(mB) < 4:
                continue
            pA = rng.permutation(mA); pB = rng.permutation(mB)
            aaA = aaA.copy(); aaA[mA] = aaA[pA]; xyzA = xyzA.copy(); xyzA[mA] = xyzA[pA]
            aaB = aaB.copy(); aaB[mB] = aaB[pB]; xyzB = xyzB.copy(); xyzB[mB] = xyzB[pB]

        psiA_raw = compute_pae_gated_interface_proximity(aaA, xyzA, pr["res1"], pae_cache.get(u1))
        psiB_raw = compute_pae_gated_interface_proximity(aaB, xyzB, pr["res2"], pae_cache.get(u2))
        n_ifA = int(np.sum(psiA_raw >= 0.45))
        n_ifB = int(np.sum(psiB_raw >= 0.45))
        if n_ifA < 2 or n_ifB < 2 or (n_ifA + n_ifB) < 5:
            continue
        n_tested += 1

        dlm_m7_all, dlm_bm_all = [], []
        dlm_A_all, dlm_B_all = [], []
        best_rec = None

        for mtag, pA_use, pB_use in (
            ("AM", psiA_raw * gA["x_am_sp"], psiB_raw * gB["x_am_sp"]),
            ("Raw", psiA_raw, psiB_raw),
        ):
            pA_c = pA_use - float(gA["w_sp"] @ pA_use) / gA["W_sp"]
            pB_c = pB_use - float(gB["w_sp"] @ pB_use) / gB["W_sp"]
            if float(np.ptp(pA_c)) < 1e-6 or float(np.ptp(pB_c)) < 1e-6:
                dlm_m7_all.extend([0.0, 0.0]); dlm_bm_all.extend([0.0, 0.0])
                dlm_A_all.append(0.0); dlm_B_all.append(0.0)
                continue

            UA, IA = _schur_1d_ui(pA_c, gA["g_m7"], gA["w_sp"], gA["X_m7"], 1.0 / (gA["pr_m7"] ** 2))
            UB, IB = _schur_1d_ui(pB_c, gB["g_m7"], gB["w_sp"], gB["X_m7"], 1.0 / (gB["pr_m7"] ** 2))
            dA, _, _ = _bf_from_ui(UA, IA, PPI_PRIOR_SCALES)
            dB, _, _ = _bf_from_ui(UB, IB, PPI_PRIOR_SCALES)
            dJ_same, gJ_same, seJ_same = _bf_from_ui(UA + UB, IA + IB, PPI_PRIOR_SCALES)
            dJ_opp, gJ_opp, seJ_opp = _bf_from_ui(UA - UB, IA + IB, PPI_PRIOR_SCALES)

            UA_bm, IA_bm = _schur_1d_ui(pA_c, gA["g_mono"], gA["w_sp"], gA["X_mono"], 1.0 / (gA["pr_mono"] ** 2))
            UB_bm, IB_bm = _schur_1d_ui(pB_c, gB["g_mono"], gB["w_sp"], gB["X_mono"], 1.0 / (gB["pr_mono"] ** 2))
            dJ_bm_same, _, _ = _bf_from_ui(UA_bm + UB_bm, IA_bm + IB_bm, PPI_PRIOR_SCALES)
            dJ_bm_opp, _, _ = _bf_from_ui(UA_bm - UB_bm, IA_bm + IB_bm, PPI_PRIOR_SCALES)

            dlm_m7_all.extend([dJ_same, dJ_opp])
            dlm_bm_all.extend([dJ_bm_same, dJ_bm_opp])
            dlm_A_all.append(dA); dlm_B_all.append(dB)

            zA = UA / math.sqrt(IA)
            zB = UB / math.sqrt(IB)
            pol = "Concordant" if dJ_same >= dJ_opp else "Opposing"
            dJ_best = max(dJ_same, dJ_opp)
            gJ_best, seJ_best = (gJ_same, seJ_same) if dJ_same >= dJ_opp else (gJ_opp, seJ_opp)
            cand = (dJ_best, pol, gJ_best, seJ_best, zA, zB, mtag, pA_use, pB_use)
            if best_rec is None or cand[0] > best_rec[0]:
                best_rec = cand

        if best_rec is None:
            continue
        l10_ppi_m7 = float((logsumexp(dlm_m7_all) - ln4) / ln10)
        l10_ppi_bm = float((logsumexp(dlm_bm_all) - ln4) / ln10)
        l10_A = float((logsumexp(dlm_A_all) - ln2) / ln10)
        l10_B = float((logsumexp(dlm_B_all) - ln2) / ln10)
        synergy = l10_ppi_m7 - max(l10_A, l10_B)
        _, pol, gamJ, seJ, zA, zB, win_m, pA_e, pB_e = best_rec
        both_contrib = (abs(zA) >= 1.5) and (abs(zB) >= 1.5)

        varA_str = ""; varB_str = ""
        if (not permute_iface) and max(l10_ppi_m7, l10_ppi_bm) >= 1.2:
            for gX, psiR, psiE, sign_x, target in (
                (gA, psiA_raw, pA_e, 1.0 if zA >= 0 else -1.0, "A"),
                (gB, psiB_raw, pB_e, 1.0 if zB >= 0 else -1.0, "B"),
            ):
                in_i = np.where(psiR >= 0.45)[0]
                sc = sign_x * gX["b_sp"] * np.sqrt(gX["w_sp"]) * psiE
                top_i = in_i[np.argsort(-sc[in_i])[:4]]
                s_txt = "; ".join(f"{gX['aa_chg'][i]}({gX['b'][i]:+.2f}SD,Z={gX['b'][i]*math.sqrt(gX['w_eff'][i]):+.1f})" for i in top_i if gX["aa_chg"][i])
                if target == "A":
                    varA_str = s_txt
                else:
                    varB_str = s_txt

        rows_out.append({
            "group": "Standing_Height",
            "complex_id": f"{gA['gene_name']}__{gB['gene_name']}",
            "gene1": gA["gene_name"], "gene2": gB["gene_name"],
            "uniprot1": u1, "uniprot2": u2,
            "source": pr["source"], "pdbs": ",".join(pr.get("pdbs", [])[:3]),
            "pDockQ": pr.get("pDockQ"),
            "n_iface_res_1": len(pr["res1"]), "n_iface_res_2": len(pr["res2"]),
            "n_iface_vars_1": n_ifA, "n_iface_vars_2": n_ifB,
            "log10_BF_ppi_cond_m7": round(l10_ppi_m7, 5),
            "log10_BF_ppi_beyond_mono": round(l10_ppi_bm, 5),
            "log10_BF_chain1_only": round(l10_A, 5),
            "log10_BF_chain2_only": round(l10_B, 5),
            "delta_synergy_log10BF": round(synergy, 5),
            "z_chain1": round(zA, 3), "z_chain2": round(zB, 3),
            "both_chains_concordant": bool(both_contrib and pol == "Concordant"),
            "both_chains_active": bool(both_contrib),
            "interface_polarity": pol,
            "gamma_ppi": round(gamJ, 4), "gamma_ppi_se": round(seJ, 4),
            "direction": ("Concordant (+)" if gamJ >= 0 else "Concordant (-)") if pol == "Concordant" else "Opposing (+/-)",
            "win_mode": win_m,
            "top_vars_1": varA_str, "top_vars_2": varB_str,
        })

    print(f"  [ppi-sBGMR-RE Height{' PERM' if permute_iface else ''}] tested {n_tested:,} heteromeric PPI complexes in {time.time()-t0:.1f}s", flush=True)
    return pd.DataFrame(rows_out)
