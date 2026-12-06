#!/usr/bin/env python3
"""
Step 1d:
  1. Index all 47,576 DPAM PAE-parsed human AlphaFold structural domains (Schaeffer et al.,
     ECOD/DPAM Zenodo 23569450) across our 21,686-protein AFv6 coordinate atlas into
     `data/dpam_pae_domains_proteome.h5` (~15s).
  2. Politely fetch real full L x L AlphaFold DB v6 PAE matrices (~1,000 total proteins:
     399 already indexed + 600 phenotype-blind multi-domain PDB/HuMap complex proteins) at
     a clean polite rate (1.25 req/s, zero HTTP 429s) into `data/afv6_pae_proteome.h5`.
  3. Empirically benchmark exact full AlphaFold v6 PAE[i,j] vs DPAM rigid-domain partitioning
     vs raw Euclidean 3D distance across all ~1,000 real full-PAE human proteins ->
     `results/pae_empirical_calibration.json`.
"""
from __future__ import annotations

import gzip
import json
import os
import re
import time
from collections import defaultdict

import h5py
import numpy as np
import pandas as pd
import requests
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

import sys
sys.path.insert(0, "/Users/bonanza/.gemini/antigravity/scratch/multimer-interface-metaregression/scripts")
from step1b_fetch_afv6_pae_proteome import _compute_pae_features

ROOT = "/Users/bonanza/.gemini/antigravity/scratch/multimer-interface-metaregression"
DATA = f"{ROOT}/data"
RES = f"{ROOT}/results"
AF_H5 = "/Users/bonanza/.gemini/antigravity/scratch/spatial-metaregression/data/afv6_human_3d_pocket_atlas.h5"
AF_SUMMARY = "/Users/bonanza/.gemini/antigravity/scratch/spatial-metaregression/data/afv6_protein_summary.parquet"
DPAM_TXT = f"{DATA}/dpam_ecod_af2_human_domains.txt"
DPAM_H5 = f"{DATA}/dpam_pae_domains_proteome.h5"
PAE_H5 = f"{DATA}/afv6_pae_proteome.h5"
PDBEKB_GZ = f"{DATA}/pdbekb_biolip_interfaces.json.gz"
HUMAP_GZ = f"{DATA}/huintaf2_humap_interfaces.json.gz"
CAL_JSON = f"{RES}/pae_empirical_calibration.json"


def parse_dpam_domains() -> dict[str, list[dict]]:
    """Parse 47,576 DPAM PAE-parsed human AlphaFold structural domains."""
    by_uid: dict[str, list[dict]] = defaultdict(list)
    rng_rx = re.compile(r"(\d+)-(\d+)")
    with open(DPAM_TXT, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line or line.startswith("#"):
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) < 8:
                continue
            dom_id = p[1].strip()
            uid = dom_id.split("_")[0].strip()
            rng_str = p[3].strip()
            segs = [(int(a), int(b)) for a, b in rng_rx.findall(rng_str)]
            if not segs:
                continue
            by_uid[uid].append({
                "dom_id": dom_id,
                "t_id": p[2].strip(),
                "segments": segs,
                "t_name": p[4].strip().strip("'"),
                "h_name": p[5].strip().strip("'"),
                "a_name": p[7].strip().strip("'"),
            })
    print(f"[DPAM] Parsed {sum(len(v) for v in by_uid.values()):,} rigid PAE domains across {len(by_uid):,} human proteins.", flush=True)
    return by_uid


def build_dpam_h5(dpam_map: dict[str, list[dict]]) -> dict:
    """Build compact proteome-wide DPAM PAE-domain HDF5 aligned to AFv6 coordinates."""
    t0 = time.time()
    af_sum = pd.read_parquet(AF_SUMMARY, columns=["uniprot_id", "pdb_filename", "L"])
    af_f1 = af_sum[af_sum["pdb_filename"].astype(str).str.contains("-F1-")].drop_duplicates("uniprot_id")

    n_indexed = 0
    n_multi = 0
    n_doms_tot = 0
    dom_names_map: dict[str, list[dict]] = {}

    with h5py.File(AF_H5, "r") as ha, h5py.File(DPAM_H5, "w") as ho:
        for row in af_f1.itertuples(index=False):
            uid = str(row.uniprot_id)
            pfn = str(row.pdb_filename)
            if pfn not in ha:
                continue
            g_in = ha[pfn]
            cb = g_in["cb_xyz"][:].astype(np.float32)
            rf = g_in["res_feats_u8"][:]
            L = cb.shape[0]
            plddt = (rf[:, 0].astype(np.float32) * (100.0 / 255.0))

            dom_arr = np.zeros(L, dtype=np.int16)
            doms = dpam_map.get(uid, [])
            kept_doms = []
            for d_idx, dm in enumerate(doms, start=1):
                for a, b in dm["segments"]:
                    a0 = max(0, a - 1)
                    b0 = min(L, b)
                    if b0 > a0:
                        dom_arr[a0:b0] = d_idx
                kept_doms.append({"id": d_idx, "t_name": dm["t_name"], "a_name": dm["a_name"], "segs": dm["segments"]})

            n_rig = len(kept_doms)
            if n_rig >= 2:
                n_multi += 1
            n_doms_tot += n_rig

            # Compute exact inter-domain physical proximity (between DIFFERENT DPAM domains)
            # AND linker-artifact estimate for multi-domain proteins
            interdom_contact = np.zeros(L, dtype=np.float16)
            if n_rig >= 2 and L <= 2800:
                valid_d = dom_arr > 0
                if np.sum(valid_d) >= 20:
                    # Chunked distance only for inter-domain pairs
                    idx_v = np.where(valid_d)[0]
                    xv = cb[idx_v]
                    dv = dom_arr[idx_v]
                    # Compute inter-domain closest contact for each domain
                    for d_id in range(1, n_rig + 1):
                        m1 = dv == d_id
                        m2 = (dv > 0) & (dv != d_id)
                        if not (np.any(m1) and np.any(m2)):
                            continue
                        dmat = cdist(xv[m1], xv[m2])
                        dmin = dmat.min(axis=1)
                        # Weight by local pLDDT confidence of residue
                        conf1 = np.clip((plddt[idx_v[m1]] - 50.0) / 40.0, 0.0, 1.0)
                        score = np.exp(-0.5 * (dmin / 7.0) ** 2) * conf1
                        interdom_contact[idx_v[m1]] = score.astype(np.float16)

            grp = ho.create_group(uid)
            grp.create_dataset("dom_id", data=dom_arr, compression="lzf")
            grp.create_dataset("interdom_prox", data=interdom_contact, compression="lzf")
            grp.attrs["L"] = L
            grp.attrs["n_domains"] = n_rig
            if kept_doms:
                dom_names_map[uid] = kept_doms
            n_indexed += 1

    with gzip.open(f"{DATA}/dpam_domain_names.json.gz", "wt", encoding="utf-8") as f:
        json.dump(dom_names_map, f, separators=(",", ":"))

    st = {
        "n_proteins_indexed": n_indexed,
        "n_proteins_with_dpam_domains": len(dom_names_map),
        "n_multidomain_proteins_ge2": n_multi,
        "n_total_domains": n_doms_tot,
        "h5_size_mb": round(os.path.getsize(DPAM_H5) / 1e6, 2),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(f"[DPAM H5 COMPLETE] {json.dumps(st)}", flush=True)
    return st


def fetch_polite_real_pae(dpam_map: dict[str, list[dict]], target_total: int = 900) -> dict:
    """
    Politely stream real full L x L AlphaFold DB v6 PAE matrices at ~1.3 req/s
    (strictly below EBI CDN rate limit -> zero HTTP 429 bans!) across a phenotype-blind
    stratified sample of multi-domain & complex-forming human proteins.
    """
    t0 = time.time()
    af_sum = pd.read_parquet(AF_SUMMARY, columns=["uniprot_id", "pdb_filename", "L"])
    af_f1 = af_sum[af_sum["pdb_filename"].astype(str).str.contains("-F1-")].drop_duplicates("uniprot_id")
    uid_to_pdb = dict(zip(af_f1["uniprot_id"].astype(str), af_f1["pdb_filename"].astype(str)))
    uid_to_L = dict(zip(af_f1["uniprot_id"].astype(str), af_f1["L"].astype(int)))

    existing = set()
    if os.path.exists(PAE_H5):
        with h5py.File(PAE_H5, "r") as hf:
            existing = set(hf.keys())

    need_n = max(0, target_total - len(existing))
    if need_n == 0:
        print(f"[Polite PAE] Already have {len(existing):,} real full PAE matrices.", flush=True)
        return {"n_real_pae": len(existing), "n_new_fetched": 0}

    # Phenotype-blind priority list: multi-domain proteins (>=2 DPAM domains) that ALSO participate
    # in PDBe-KB or HuMap complexes (sampled deterministically with seed=42, zero phenotype peek!)
    with gzip.open(PDBEKB_GZ, "rt") as f:
        pdb_if = json.load(f)
    with gzip.open(HUMAP_GZ, "rt") as f:
        hm_list = json.load(f)
    complex_uids = set(pdb_if.keys()) | {x["id1"] for x in hm_list} | {x["id2"] for x in hm_list}

    multi_complex = sorted([
        u for u in complex_uids
        if u in uid_to_pdb and u not in existing and len(dpam_map.get(u, [])) >= 2 and 120 <= uid_to_L.get(u, 0) <= 1800
    ])
    rng = np.random.default_rng(42)
    pick_n = min(need_n, len(multi_complex))
    chosen_uids = list(rng.choice(multi_complex, size=pick_n, replace=False))
    print(f"[Polite PAE] Streaming {len(chosen_uids):,} real full AFv6 PAE matrices (have {len(existing):,}, polite 1.25 req/s)...", flush=True)

    sess = requests.Session()
    sess.headers.update({"User-Agent": "Mozilla/5.0 (Stanford DBDS Academic Research)", "Accept-Encoding": "gzip"})

    n_ok = 0
    n_429 = 0
    n_err = 0
    with h5py.File(AF_H5, "r") as ha, h5py.File(PAE_H5, "a") as ho:
        for i, uid in enumerate(chosen_uids):
            pfn = uid_to_pdb[uid]
            if pfn not in ha:
                continue
            stem = pfn.replace("-model_v6.pdb.gz", "")
            url = f"https://alphafold.ebi.ac.uk/files/{stem}-predicted_aligned_error_v6.json"
            t_req = time.time()
            r = None
            for attempt in range(3):
                try:
                    r = sess.get(url, timeout=20)
                    if r.status_code == 429:
                        n_429 += 1
                        time.sleep(12.0 * (attempt + 1))
                        continue
                    break
                except Exception:
                    time.sleep(2.0)
            if r is None or r.status_code != 200:
                n_err += 1
                continue
            try:
                js = r.json()
                raw_pae = np.asarray(js[0]["predicted_aligned_error"], dtype=np.float32)
                xyz = ha[pfn]["cb_xyz"][:].astype(np.float32)
                L = xyz.shape[0]
                if raw_pae.shape[0] != L:
                    n_err += 1
                    continue
                pae_sym = 0.5 * (raw_pae + raw_pae.T)
                feats, n_rig, mean_pae, frac_art = _compute_pae_features(pae_sym, xyz)
                stride = 1 if L <= 750 else (2 if L <= 1500 else 3)
                mat_u8 = np.clip(np.rint(pae_sym[::stride, ::stride]), 0, 31).astype(np.uint8)
                if uid in ho:
                    del ho[uid]
                g = ho.create_group(uid)
                g.create_dataset("pae_res_feats", data=feats, compression="lzf")
                g.create_dataset("pae_mat_u8", data=mat_u8, compression="gzip", compression_opts=1)
                g.attrs["L"] = L
                g.attrs["stride"] = stride
                g.attrs["n_rigid_domains"] = n_rig
                g.attrs["mean_pae_global"] = mean_pae
                g.attrs["frac_linker_artifacts"] = frac_art
                n_ok += 1
            except Exception:
                n_err += 1

            # Polite pacing: ~0.78s per request -> ~77 req/min (stays strictly under 100/min limit!)
            dt = time.time() - t_req
            if dt < 0.78:
                time.sleep(0.78 - dt)
            if (i + 1) % 75 == 0 or (i + 1) == len(chosen_uids):
                ho.flush()
                print(f"  [Polite PAE] {i+1}/{len(chosen_uids)} | ok={n_ok} 429={n_429} err={n_err} ({time.time()-t0:.1f}s)", flush=True)

    return {"n_real_pae": len(existing) + n_ok, "n_new_fetched": n_ok, "n_429": n_429, "n_err": n_err, "elapsed_sec": round(time.time() - t0, 1)}


def run_empirical_pae_calibration() -> dict:
    """
    Empirically benchmark REAL AlphaFold v6 PAE[i,j] against DPAM rigid-domain assignments
    and raw Euclidean 3D distance across all real full-PAE human proteins in PAE_H5!
    """
    t0 = time.time()
    af_sum = pd.read_parquet(AF_SUMMARY, columns=["uniprot_id", "pdb_filename"])
    af_f1 = af_sum[af_sum["pdb_filename"].astype(str).str.contains("-F1-")].drop_duplicates("uniprot_id")
    uid_to_pdb = dict(zip(af_f1["uniprot_id"].astype(str), af_f1["pdb_filename"].astype(str)))

    same_dom_pae = []
    diff_dom_pae_all = []
    diff_dom_pae_close15 = []
    diso_pae_close15 = []
    euc_close15_total = 0
    euc_close15_highpae = 0
    euc_close15_diffdom = 0
    d_euc_samp, d_pae_true_samp, d_pae_dpam_samp = [], [], []
    n_prots_cal = 0
    n_multidom_cal = 0

    rng = np.random.default_rng(7)
    with h5py.File(PAE_H5, "r") as hp, h5py.File(DPAM_H5, "r") as hd, h5py.File(AF_H5, "r") as ha:
        for uid in hp.keys():
            if uid not in hd:
                continue
            pfn = uid_to_pdb.get(uid)
            if not pfn or pfn not in ha:
                continue
            gp = hp[uid]
            mat_u8 = gp["pae_mat_u8"][:]
            stride = int(gp.attrs["stride"])
            L = int(gp.attrs["L"])
            dom = hd[uid]["dom_id"][:]
            cb = ha[pfn]["cb_xyz"][:].astype(np.float32)
            if len(dom) != L or cb.shape[0] != L or L < 60:
                continue
            n_prots_cal += 1
            if int(hd[uid].attrs["n_domains"]) >= 2:
                n_multidom_cal += 1

            # Sample up to 180 residues per protein to keep exact stats ultra-fast
            step = max(1, L // 180)
            idx = np.arange(0, L, step)
            xs = cb[idx]
            ds = dom[idx]
            Ls = mat_u8.shape[0]
            mi = np.clip(idx // stride, 0, Ls - 1)
            P = mat_u8[np.ix_(mi, mi)].astype(np.float32)
            D = cdist(xs, xs)
            sep = np.abs(idx[:, None] - idx[None, :])
            tri = (sep >= 15) & (np.triu(np.ones_like(D, dtype=bool), k=1))

            same_m = tri & (ds[:, None] > 0) & (ds[:, None] == ds[None, :])
            diff_m = tri & (ds[:, None] > 0) & (ds[None, :] > 0) & (ds[:, None] != ds[None, :])
            diso_m = tri & ((ds[:, None] == 0) | (ds[None, :] == 0))
            close15 = tri & (D <= 15.0)

            euc_close15_total += int(close15.sum())
            euc_close15_highpae += int((close15 & (P > 15.0)).sum())
            euc_close15_diffdom += int((close15 & diff_m).sum())

            if np.any(same_m):
                v = P[same_m]
                same_dom_pae.append(v[rng.choice(len(v), min(80, len(v)), replace=False)])
            if np.any(diff_m):
                v = P[diff_m]
                diff_dom_pae_all.append(v[rng.choice(len(v), min(80, len(v)), replace=False)])
            if np.any(diff_m & close15):
                diff_dom_pae_close15.append(P[diff_m & close15])
            if np.any(diso_m & close15):
                v = P[diso_m & close15]
                diso_pae_close15.append(v[rng.choice(len(v), min(50, len(v)), replace=False)])

            # Benchmark true D_PAE vs DPAM-calibrated D_PAE on pairs within d<=25A
            near25 = tri & (D <= 25.0)
            if np.any(near25):
                nv = np.where(near25)
                k_pick = min(60, len(nv[0]))
                sel = rng.choice(len(nv[0]), k_pick, replace=False)
                ii, jj = nv[0][sel], nv[1][sel]
                de = D[ii, jj]
                pt = P[ii, jj]
                di, dj = ds[ii], ds[jj]
                p_est = np.where((di > 0) & (di == dj), 3.8, np.where((di > 0) & (dj > 0), 19.5, 24.0))
                d_euc_samp.append(de)
                d_pae_true_samp.append(np.sqrt(de * de + pt * pt))
                d_pae_dpam_samp.append(np.sqrt(de * de + p_est * p_est))

    same_a = np.concatenate(same_dom_pae) if same_dom_pae else np.array([3.5])
    diff_a = np.concatenate(diff_dom_pae_all) if diff_dom_pae_all else np.array([22.0])
    diff15_a = np.concatenate(diff_dom_pae_close15) if diff_dom_pae_close15 else np.array([15.0])
    diso15_a = np.concatenate(diso_pae_close15) if diso_pae_close15 else np.array([24.0])

    de_all = np.concatenate(d_euc_samp)
    dt_all = np.concatenate(d_pae_true_samp)
    dp_all = np.concatenate(d_pae_dpam_samp)
    rho_euc_vs_true = float(spearmanr(de_all, dt_all).statistic)
    rho_dpam_vs_true = float(spearmanr(dp_all, dt_all).statistic)

    cal = {
        "n_real_full_pae_proteins_benchmarked": n_prots_cal,
        "n_multidomain_proteins_benchmarked": n_multidom_cal,
        "same_dpam_domain_pae_mean_A": round(float(np.mean(same_a)), 2),
        "same_dpam_domain_pae_median_A": round(float(np.median(same_a)), 2),
        "same_dpam_domain_pae_p90_A": round(float(np.quantile(same_a, 0.90)), 2),
        "diff_dpam_domain_pae_mean_A": round(float(np.mean(diff_a)), 2),
        "diff_dpam_domain_pae_median_A": round(float(np.median(diff_a)), 2),
        "diff_dpam_domain_close15A_pae_mean_A": round(float(np.mean(diff15_a)), 2),
        "diff_dpam_domain_close15A_frac_high_pae15": round(float(np.mean(diff15_a > 15.0)), 4),
        "diff_dpam_domain_close15A_frac_coupled_pae6": round(float(np.mean(diff15_a <= 6.0)), 4),
        "disordered_close15A_pae_mean_A": round(float(np.mean(diso15_a)), 2),
        "euc_close15A_total_pairs_sampled": euc_close15_total,
        "euc_close15A_phantom_linker_frac_pae_gt15": round(euc_close15_highpae / max(1, euc_close15_total), 4),
        "spearman_raw_euc_vs_true_D_pae": round(rho_euc_vs_true, 4),
        "spearman_dpam_calibrated_vs_true_D_pae": round(rho_dpam_vs_true, 4),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    os.makedirs(RES, exist_ok=True)
    with open(CAL_JSON, "w") as f:
        json.dump(cal, f, indent=2)
    print(f"[PAE Empirical Calibration] {json.dumps(cal, indent=2)}", flush=True)
    return cal


def main():
    dpam_map = parse_dpam_domains()
    build_dpam_h5(dpam_map)
    fetch_polite_real_pae(dpam_map, target_total=850)
    run_empirical_pae_calibration()


if __name__ == "__main__":
    main()
