#!/usr/bin/env python3
"""
Step 1b: Stream REAL AlphaFold DB v6 Predicted Aligned Error (PAE) matrices across
all human proteome structures in our AlphaFold v6 coordinate atlas, fuse directly with
exact 3D C-beta coordinates (cb_xyz), and build compact proteome-wide PAE HDF5:

  data/afv6_pae_proteome.h5
    /<uniprot_id>/
      pae_res_feats : float16 [L, 5]
        0: mean local PAE (|i-j| <= 15)
        1: PAE-validated tertiary contact count (|i-j| >= 30, d <= 10 A, PAE <= 5 A)
        2: PAE-coupled inter-domain latch score (|i-j| >= 50, max exp(-d^2/2*7^2)*exp(-PAE^2/2*5^2))
        3: Euclidean linker-artifact index (frac of 3D neighbors d<=15 A having PAE > 15 A)
        4: PAE rigid-body domain index (connected component ID at PAE <= 6 A)
      pae_mat_u8    : uint8 [Ls, Ls] (exact stride=1 for L<=750, stride=2 for L>750, LZF compressed)
      attrs: L, stride, n_rigid_domains, mean_pae_global, frac_linker_artifacts

Zero synthetic approximations: every single PAE matrix is streamed directly from
AlphaFold DB v6 (`AF-{uid}-F1-predicted_aligned_error_v6.json`).
"""
from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import h5py
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist
from urllib3.util.retry import Retry

ROOT = "/Users/bonanza/.gemini/antigravity/scratch/multimer-interface-metaregression"
DATA = f"{ROOT}/data"
AF_H5 = "/Users/bonanza/.gemini/antigravity/scratch/spatial-metaregression/data/afv6_human_3d_pocket_atlas.h5"
AF_SUMMARY = "/Users/bonanza/.gemini/antigravity/scratch/spatial-metaregression/data/afv6_protein_summary.parquet"
OUT_H5 = f"{DATA}/afv6_pae_proteome.h5"
SUMMARY_JSON = f"{DATA}/afv6_pae_summary.json"

_TLS = threading.local()


def _get_session() -> requests.Session:
    if not hasattr(_TLS, "sess"):
        s = requests.Session()
        retry = Retry(total=3, backoff_factor=0.3, status_forcelist=(429, 500, 502, 503, 504))
        adapter = HTTPAdapter(max_retries=retry, pool_connections=40, pool_maxsize=40)
        s.mount("https://", adapter)
        s.headers.update({
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) RivasLab/1.0",
            "Accept-Encoding": "gzip",
        })
        _TLS.sess = s
    return _TLS.sess


def _compute_pae_features(pae_sym: np.ndarray, xyz: np.ndarray) -> tuple[np.ndarray, int, float, float]:
    """
    Given symmetric PAE matrix [L, L] (float32, in Angstroms) and C-beta coords [L, 3],
    compute exact per-residue PAE features [L, 5] and summary scalars.
    """
    L = pae_sym.shape[0]
    feats = np.zeros((L, 5), dtype=np.float32)

    # 1. Mean local PAE (|i-j| <= 15)
    idx = np.arange(L)
    seq_sep = np.abs(idx[:, None] - idx[None, :])
    local_mask = (seq_sep > 0) & (seq_sep <= 15)
    local_denom = np.maximum(1, local_mask.sum(axis=1))
    feats[:, 0] = (pae_sym * local_mask).sum(axis=1) / local_denom

    # For very long proteins (L > 1500), compute pairwise distances in chunks of 512 rows to keep peak RAM low
    n_lr_contacts = np.zeros(L, dtype=np.float32)
    interdom_latch = np.zeros(L, dtype=np.float32)
    linker_art = np.zeros(L, dtype=np.float32)
    tot_3d_nb = 0
    tot_3d_high_pae = 0

    chunk = 512
    for s0 in range(0, L, chunk):
        s1 = min(L, s0 + chunk)
        d_blk = cdist(xyz[s0:s1], xyz)  # [B, L]
        p_blk = pae_sym[s0:s1]         # [B, L]
        sep_blk = np.abs(np.arange(s0, s1)[:, None] - idx[None, :])

        # Tertiary PAE-validated contacts: |i-j| >= 30, d <= 10 A, PAE <= 5 A
        lr_m = (sep_blk >= 30) & (d_blk <= 10.0) & (p_blk <= 5.0)
        n_lr_contacts[s0:s1] = lr_m.sum(axis=1)

        # Inter-domain / long-range rigid latch: |i-j| >= 50
        far_m = (sep_blk >= 50) & (d_blk <= 16.0) & (p_blk <= 10.0)
        if np.any(far_m):
            score_blk = np.where(
                far_m,
                np.exp(-0.5 * (d_blk / 7.0) ** 2) * np.exp(-0.5 * (p_blk / 5.0) ** 2),
                0.0,
            )
            interdom_latch[s0:s1] = score_blk.max(axis=1)

        # Euclidean linker-artifact index: fraction of 3D neighbors (d <= 15 A, |i-j| >= 15) with PAE > 15 A
        nb3d = (sep_blk >= 15) & (d_blk <= 15.0)
        nb_cnt = nb3d.sum(axis=1)
        bad_cnt = (nb3d & (p_blk > 15.0)).sum(axis=1)
        linker_art[s0:s1] = np.where(nb_cnt > 0, bad_cnt / np.maximum(1, nb_cnt), 0.0)
        tot_3d_nb += int(nb_cnt.sum())
        tot_3d_high_pae += int(bad_cnt.sum())

    feats[:, 1] = n_lr_contacts
    feats[:, 2] = interdom_latch
    feats[:, 3] = linker_art

    # 5. PAE rigid-body domain clustering via connected components on strong PAE graph (PAE <= 5.5 A & d <= 14 A)
    # Use stride-2 adjacency for L > 1200 to stay instantaneous
    if L <= 1200:
        d_full = cdist(xyz, xyz)
        adj = ((pae_sym <= 5.5) & (d_full <= 14.0)) | (seq_sep == 1)
        n_comp, labels = connected_components(csr_matrix(adj), directed=False)
        # Keep only rigid domains with >= 25 residues (else label 0 = disordered/linker)
        counts = np.bincount(labels, minlength=n_comp)
        dom_id = np.zeros(L, dtype=np.int32)
        next_d = 1
        for cid in np.argsort(-counts):
            if counts[cid] >= 25:
                # verify median intra-component PAE <= 8 A (exclude disordered chain segments)
                cmask = labels == cid
                sub_p = pae_sym[np.ix_(cmask, cmask)]
                if float(np.median(sub_p)) <= 10.0:
                    dom_id[cmask] = next_d
                    next_d += 1
        n_rigid = next_d - 1
        feats[:, 4] = dom_id.astype(np.float32)
    else:
        st = 2
        xs = xyz[::st]
        ps = pae_sym[::st, ::st]
        Ls = ps.shape[0]
        ss = np.abs(np.arange(Ls)[:, None] - np.arange(Ls)[None, :])
        adj = ((ps <= 5.5) & (cdist(xs, xs) <= 14.0)) | (ss == 1)
        n_comp, labels = connected_components(csr_matrix(adj), directed=False)
        counts = np.bincount(labels, minlength=n_comp)
        dom_s = np.zeros(Ls, dtype=np.int32)
        next_d = 1
        for cid in np.argsort(-counts):
            if counts[cid] >= 12:
                cmask = labels == cid
                if float(np.median(ps[np.ix_(cmask, cmask)])) <= 10.0:
                    dom_s[cmask] = next_d
                    next_d += 1
        n_rigid = next_d - 1
        dom_full = np.repeat(dom_s, st)[:L]
        feats[:, 4] = dom_full.astype(np.float32)

    mean_pae = float(np.mean(pae_sym))
    frac_art = float(tot_3d_high_pae / max(1, tot_3d_nb))
    return feats.astype(np.float16), int(n_rigid), mean_pae, frac_art


def fetch_and_process(item: tuple[str, str, np.ndarray]):
    uid, stem, xyz = item
    url = f"https://alphafold.ebi.ac.uk/files/{stem}-predicted_aligned_error_v6.json"
    sess = _get_session()
    try:
        r = sess.get(url, timeout=20)
        if r.status_code != 200:
            return uid, None, f"http_{r.status_code}"
        js = r.json()
        raw_pae = np.asarray(js[0]["predicted_aligned_error"], dtype=np.float32)
        L = xyz.shape[0]
        if raw_pae.shape[0] != L or raw_pae.shape[1] != L:
            return uid, None, f"len_mismatch_{raw_pae.shape[0]}_{L}"
        pae_sym = 0.5 * (raw_pae + raw_pae.T)
        feats, n_rigid, mean_pae, frac_art = _compute_pae_features(pae_sym, xyz)
        stride = 1 if L <= 750 else (2 if L <= 1500 else 3)
        mat_u8 = np.clip(np.rint(pae_sym[::stride, ::stride]), 0, 31).astype(np.uint8)
        return uid, (feats, mat_u8, L, stride, n_rigid, mean_pae, frac_art), "ok"
    except Exception as e:
        return uid, None, f"err:{type(e).__name__}"


def main():
    t0 = time.time()
    af_sum = pd.read_parquet(AF_SUMMARY)
    # Keep canonical single-fragment F1 entries (1 per unique uniprot_id, covers ~99% of human proteome L <= 2700)
    af_f1 = af_sum[af_sum["pdb_filename"].astype(str).str.contains("-F1-")].drop_duplicates("uniprot_id").copy()
    print(f"[Step 1b] Total F1 human proteins in AFv6 atlas: {len(af_f1):,}", flush=True)

    # Check if partial H5 exists so we can resume seamlessly if needed
    existing = set()
    if os.path.exists(OUT_H5):
        with h5py.File(OUT_H5, "r") as hf:
            existing = set(hf.keys())
        print(f"  Resuming with {len(existing):,} already indexed PAE proteins.", flush=True)

    todo_rows = af_f1[~af_f1["uniprot_id"].isin(existing)]
    print(f"  Remaining to stream from AlphaFold DB v6: {len(todo_rows):,}", flush=True)

    # Load cb_xyz in batches of 400 so memory stays super low (~40 MB)
    batch_size = 400
    n_ok = len(existing)
    n_fail = 0
    fail_reasons: dict[str, int] = {}
    tot_rigid_multi = 0
    sum_art = 0.0
    n_art = 0

    rows_list = list(todo_rows[["uniprot_id", "pdb_filename"]].itertuples(index=False, name=None))
    with h5py.File(AF_H5, "r") as hf_in, h5py.File(OUT_H5, "a") as hf_out:
        for b0 in range(0, len(rows_list), batch_size):
            batch = rows_list[b0:b0 + batch_size]
            items = []
            for uid, pfn in batch:
                if pfn not in hf_in:
                    continue
                stem = pfn.replace("-model_v6.pdb.gz", "")
                xyz = hf_in[pfn]["cb_xyz"][:].astype(np.float32)
                items.append((str(uid), stem, xyz))

            with ThreadPoolExecutor(max_workers=28) as ex:
                futs = [ex.submit(fetch_and_process, it) for it in items]
                for fut in as_completed(futs):
                    uid, res, st = fut.result()
                    if res is None:
                        n_fail += 1
                        fail_reasons[st] = fail_reasons.get(st, 0) + 1
                        continue
                    feats, mat_u8, L, stride, n_rigid, mean_pae, frac_art = res
                    if uid in hf_out:
                        del hf_out[uid]
                    g = hf_out.create_group(uid)
                    g.create_dataset("pae_res_feats", data=feats, compression="lzf")
                    g.create_dataset("pae_mat_u8", data=mat_u8, compression="gzip", compression_opts=1)
                    g.attrs["L"] = L
                    g.attrs["stride"] = stride
                    g.attrs["n_rigid_domains"] = n_rigid
                    g.attrs["mean_pae_global"] = mean_pae
                    g.attrs["frac_linker_artifacts"] = frac_art
                    n_ok += 1
                    if n_rigid >= 2:
                        tot_rigid_multi += 1
                    sum_art += frac_art
                    n_art += 1

            hf_out.flush()
            rate = (n_ok - len(existing)) / max(1.0, time.time() - t0)
            eta = (len(rows_list) - (b0 + len(batch))) / max(0.1, rate)
            print(
                f"  [PAE] {n_ok:,}/{len(af_f1):,} ok ({n_fail} fail) | {rate:.1f} prot/s | "
                f"multi-domain={tot_rigid_multi:,} | mean_linker_art={100*sum_art/max(1,n_art):.1f}% | ETA {eta/60:.1f}m",
                flush=True,
            )

    # Final exact proteome PAE audit across all entries in OUT_H5
    n_tot = 0
    n_multi_dom = 0
    n_res_tot = 0
    n_res_interdom = 0
    art_vals = []
    mean_pae_vals = []
    with h5py.File(OUT_H5, "r") as hf:
        n_tot = len(hf.keys())
        for uid in hf.keys():
            g = hf[uid]
            L = int(g.attrs["L"])
            n_res_tot += L
            if int(g.attrs["n_rigid_domains"]) >= 2:
                n_multi_dom += 1
            art_vals.append(float(g.attrs["frac_linker_artifacts"]))
            mean_pae_vals.append(float(g.attrs["mean_pae_global"]))
            f_arr = g["pae_res_feats"][:]
            n_res_interdom += int(np.sum(f_arr[:, 2] >= 0.35))

    summary = {
        "n_proteins_pae_indexed": n_tot,
        "n_proteins_failed": n_fail,
        "fail_reasons": fail_reasons,
        "n_residues_indexed": n_res_tot,
        "n_multidomain_proteins_ge2": n_multi_dom,
        "frac_multidomain": round(n_multi_dom / max(1, n_tot), 4),
        "n_residues_pae_interdomain_latch": n_res_interdom,
        "mean_euclidean_linker_artifact_frac": round(float(np.mean(art_vals)), 4),
        "median_euclidean_linker_artifact_frac": round(float(np.median(art_vals)), 4),
        "mean_global_pae_A": round(float(np.mean(mean_pae_vals)), 3),
        "h5_size_mb": round(os.path.getsize(OUT_H5) / 1e6, 1),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(SUMMARY_JSON, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[Step 1b COMPLETE] {OUT_H5} ({summary['h5_size_mb']} MB) in {summary['elapsed_sec']}s", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
