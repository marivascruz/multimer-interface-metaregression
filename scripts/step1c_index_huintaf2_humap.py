#!/usr/bin/env python3
"""
Step 1c: Download Burke et al. (Nature Structural & Molecular Biology, 2023)
AlphaFold2 Human Protein Complex Models (`humap.zip`, 3.5 GB), stream-parse ALL
high-confidence predicted human PPI heterodimers (`pDockQ >= 0.23`, 2,622 complexes)
directly from the ZIP archive, compute exact heavy-atom (<= 5.0 A) and C-beta
(<= 8.0 A) inter-chain interface residues in canonical UniProt coordinates, save
top complex PDBs for 3D spotlight rendering, and immediately reclaim humap.zip!
"""
from __future__ import annotations

import gzip
import json
import os
import subprocess
import time
import zipfile
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

ROOT = "/Users/bonanza/.gemini/antigravity/scratch/multimer-interface-metaregression"
DATA = f"{ROOT}/data"
TABLE_CSV = f"{DATA}/table_AF2_HURI_HuMap_UNIQUE.csv"
HUMAP_ZIP = f"{DATA}/humap.zip"
OUT_GZ = f"{DATA}/huintaf2_humap_interfaces.json.gz"
SUMMARY_JSON = f"{DATA}/huintaf2_humap_summary.json"
CACHE_PDB_DIR = f"{DATA}/humap_highconf_pdbs"


def parse_pdb_chains_cb_heavy(pdb_bytes: bytes) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], dict[int, np.ndarray], dict[int, np.ndarray]]:
    """
    Parse chain A and chain B C-beta (or CA for GLY) coordinates and heavy-atom coords.
    Burke et al. HuMap AF2 dimer PDBs store protein 1 in chain A (1..L1) and protein 2
    in chain B (1..L2) or consecutive residue indices after TER.
    """
    chains_cb: list[dict[int, np.ndarray]] = [{}, {}]
    chains_heavy: list[dict[int, list[list[float]]]] = [defaultdict(list), defaultdict(list)]
    cur_chain_idx = 0
    seen_chain_ids: dict[str, int] = {}
    prev_res = -1

    for raw_line in pdb_bytes.splitlines():
        if raw_line.startswith(b"TER"):
            if chains_cb[0]:
                cur_chain_idx = 1
                prev_res = -1
            continue
        if not raw_line.startswith(b"ATOM  "):
            continue
        atom = raw_line[12:16].strip()
        if atom.startswith(b"H"):
            continue
        resname = raw_line[17:20].strip()
        cid = raw_line[21:22].decode("ascii", errors="ignore").strip() or "A"
        try:
            resseq = int(raw_line[22:26])
            x = float(raw_line[30:38])
            y = float(raw_line[38:46])
            z = float(raw_line[46:54])
        except ValueError:
            continue

        if cid not in seen_chain_ids:
            if len(seen_chain_ids) == 0:
                seen_chain_ids[cid] = 0
            else:
                seen_chain_ids[cid] = 1
        c_idx = seen_chain_ids[cid]
        if c_idx == 0 and cur_chain_idx == 1:
            c_idx = 1
        elif c_idx == 0 and prev_res > 0 and resseq < prev_res - 5:
            c_idx = 1
            cur_chain_idx = 1
        prev_res = resseq

        if c_idx > 1:
            continue
        chains_heavy[c_idx][resseq].append([x, y, z])
        if atom == b"CB" or (resname == b"GLY" and atom == b"CA"):
            chains_cb[c_idx][resseq] = np.array([x, y, z], dtype=np.float32)
        elif atom == b"CA" and resseq not in chains_cb[c_idx]:
            chains_cb[c_idx][resseq] = np.array([x, y, z], dtype=np.float32)

    return chains_cb[0], chains_cb[1], chains_heavy[0], chains_heavy[1]


def extract_interface_residues(cb1, cb2, hv1, hv2, cb_cutoff: float = 8.0, heavy_cutoff: float = 5.0):
    if not cb1 or not cb2:
        return [], [], 0.0
    r1 = np.array(sorted(cb1.keys()), dtype=np.int32)
    r2 = np.array(sorted(cb2.keys()), dtype=np.int32)
    # Normalize chain 2 numbering to 1-indexed if FoldDock offset chain B by L1 (e.g. start > 1)
    offset2 = 0
    if r2[0] > 1 and r2[0] >= r1[-1]:
        offset2 = int(r2[0]) - 1

    X1 = np.vstack([cb1[int(r)] for r in r1])
    X2 = np.vstack([cb2[int(r)] for r in r2])
    D_cb = cdist(X1, X2)
    min_d1 = D_cb.min(axis=1)
    min_d2 = D_cb.min(axis=0)

    # First pass C-beta <= 10 A candidates, then exact heavy-atom <= 5.0 A OR C-beta <= 8.0 A
    cand1 = set(r1[min_d1 <= 11.0].tolist())
    cand2 = set(r2[min_d2 <= 11.0].tolist())
    if1 = set(r1[min_d1 <= cb_cutoff].tolist())
    if2 = set(r2[min_d2 <= cb_cutoff].tolist())

    # Exact heavy-atom confirmation for tight contacts <= 5.0 A
    for a in cand1:
        ha = np.asarray(hv1[a], dtype=np.float32)
        for b in cand2:
            if abs(float(np.linalg.norm(cb1[a] - cb2[b]))) > 12.5:
                continue
            hb = np.asarray(hv2[b], dtype=np.float32)
            if float(cdist(ha, hb).min()) <= heavy_cutoff:
                if1.add(a)
                if2.add(b)

    res1 = sorted(int(r) for r in if1)
    res2 = sorted(int(r) - offset2 for r in if2 if int(r) - offset2 >= 1)
    min_cb_overall = float(D_cb.min())
    return res1, res2, min_cb_overall


def main():
    t0 = time.time()
    os.makedirs(CACHE_PDB_DIR, exist_ok=True)
    af = pd.read_csv(TABLE_CSV, low_memory=False)
    hm = af[(af["pDockQ"] >= 0.23) & (af["Dataset"].astype(str).str.contains("HuMap"))].copy()
    print(f"[Step 1c] Target HuMap AF-Multimer pairs (pDockQ >= 0.23): {len(hm):,}", flush=True)

    if not os.path.exists(HUMAP_ZIP):
        print(f"[Step 1c] Downloading humap.zip (3.5 GB) from archive.bioinfo.se...", flush=True)
        subprocess.check_call([
            "curl", "-fL", "--retry", "3",
            "https://archive.bioinfo.se/huintaf2/humap.zip",
            "-o", HUMAP_ZIP,
        ])
        print(f"  Downloaded humap.zip ({os.path.getsize(HUMAP_ZIP)/1e9:.2f} GB) in {time.time()-t0:.1f}s", flush=True)

    # Map structure filename -> metadata row
    wanted: dict[str, dict] = {}
    for _, row in hm.iterrows():
        sf = str(row.get("structure_file") or "").strip()
        if not sf:
            continue
        wanted[os.path.basename(sf)] = {
            "id1": str(row["id1"]).strip(),
            "id2": str(row["id2"]).strip(),
            "gene1": str(row.get("Gen.id1") or "").strip(),
            "gene2": str(row.get("Gen.id2") or "").strip(),
            "pDockQ": float(row["pDockQ"]),
            "if_plddt": float(row["IF_plDDT"]) if pd.notna(row["IF_plDDT"]) else None,
            "has_pdb": bool(pd.notna(row.get("PDB")) and str(row.get("PDB")).strip() != ""),
            "pdb_ref": str(row.get("PDB") or "").strip() if pd.notna(row.get("PDB")) else "",
        }

    pairs_out = []
    n_found = 0
    n_novel_no_pdb = 0
    n_saved_pdbs = 0

    with zipfile.ZipFile(HUMAP_ZIP, "r") as zf:
        all_names = zf.namelist()
        print(f"  humap.zip contains {len(all_names):,} entries; indexing matched pDockQ >= 0.23 models...", flush=True)
        for zname in all_names:
            bn = os.path.basename(zname)
            if bn not in wanted:
                continue
            meta = wanted[bn]
            # Check orientation: in HuMap, filename is "{A}-{B}.pdb" where A=chain 1, B=chain 2
            stem = bn.replace(".pdb", "")
            parts = stem.split("-")
            if len(parts) == 2:
                c1_uid, c2_uid = parts[0], parts[1]
                if c1_uid == meta["id2"] and c2_uid == meta["id1"]:
                    meta = dict(meta)
                    meta["id1"], meta["id2"] = meta["id2"], meta["id1"]
                    meta["gene1"], meta["gene2"] = meta["gene2"], meta["gene1"]

            pdb_bytes = zf.read(zname)
            cb1, cb2, hv1, hv2 = parse_pdb_chains_cb_heavy(pdb_bytes)
            r1, r2, min_d = extract_interface_residues(cb1, cb2, hv1, hv2)
            if len(r1) < 3 or len(r2) < 3:
                continue
            n_found += 1
            if not meta["has_pdb"]:
                n_novel_no_pdb += 1
            pairs_out.append({
                "id1": meta["id1"],
                "id2": meta["id2"],
                "gene1": meta["gene1"],
                "gene2": meta["gene2"],
                "pDockQ": round(meta["pDockQ"], 4),
                "if_plddt": round(meta["if_plddt"], 2) if meta["if_plddt"] is not None else None,
                "has_exp_pdb": meta["has_pdb"],
                "pdb_ref": meta["pdb_ref"],
                "res1": r1,
                "res2": r2,
                "n_res1": len(r1),
                "n_res2": len(r2),
                "min_cb_A": round(min_d, 2),
                "structure_file": bn,
            })
            # Cache compressed high-confidence PDBs (pDockQ >= 0.45) for direct 3D multi-chain visualization!
            if meta["pDockQ"] >= 0.45:
                gz_p = os.path.join(CACHE_PDB_DIR, bn + ".gz")
                with gzip.open(gz_p, "wb", compresslevel=5) as gz_f:
                    gz_f.write(pdb_bytes)
                n_saved_pdbs += 1
            if n_found % 500 == 0:
                print(f"  Indexed {n_found:,} AF-Multimer complexes ({time.time()-t0:.1f}s)...", flush=True)

    with gzip.open(OUT_GZ, "wt", encoding="utf-8") as f:
        json.dump(pairs_out, f, separators=(",", ":"))

    # Delete 3.5 GB raw zip cleanly to keep disk space ample
    if os.path.exists(HUMAP_ZIP):
        os.remove(HUMAP_ZIP)
        print("  Reclaimed 3.5 GB humap.zip cleanly.", flush=True)

    uniq_prots = len({p["id1"] for p in pairs_out} | {p["id2"] for p in pairs_out})
    summary = {
        "n_complexes_indexed": len(pairs_out),
        "n_complexes_pdockq_ge_050": sum(1 for p in pairs_out if p["pDockQ"] >= 0.50),
        "n_novel_without_exp_pdb": n_novel_no_pdb,
        "n_unique_proteins": uniq_prots,
        "n_highconf_3d_pdbs_cached": n_saved_pdbs,
        "out_size_mb": round(os.path.getsize(OUT_GZ) / 1e6, 2),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(SUMMARY_JSON, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[Step 1c COMPLETE] {OUT_GZ} ({summary['out_size_mb']} MB) in {summary['elapsed_sec']}s", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
