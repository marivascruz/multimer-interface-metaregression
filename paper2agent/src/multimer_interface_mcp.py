#!/usr/bin/env python3
"""
Paper2Agent Model Context Protocol (MCP) Server for:
  "Biological Assemblies, PPI/DNA Interfaces, and PAE-Weighted 3D Spatial Bayesian
   Meta-Regression Reveal Quaternary Disease Signals Beyond Monomer Models"
  Manuel A. Rivas — Rivas Lab, Department of Biomedical Data Science, Stanford University

Zero external dependencies (Python 3.9+ stdlib only). Speaks MCP JSON-RPC 2.0 over stdio
and auto-caches verified static data from https://marivascruz.github.io/multimer-interface-metaregression/
when run outside a local checkout.
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
import sys
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

SERVER_NAME = "multimer-interface-metaregression-paper2agent"
SERVER_VERSION = "1.0.0"
PROTOCOL_VERSION = "2024-11-05"

PORTAL_URL = "https://marivascruz.github.io/multimer-interface-metaregression/"
DATA_BASE_URL = "https://marivascruz.github.io/multimer-interface-metaregression/data"
REPO_URL = "https://github.com/marivascruz/multimer-interface-metaregression"

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = Path.home() / ".cache" / "rivas-paper2agent" / "multimer-interface-metaregression"
_MEM: Dict[str, Any] = {}


def _load_json(rel_path: str) -> Any:
    if rel_path in _MEM:
        return _MEM[rel_path]
    for base in (REPO_ROOT / "docs" / "data", REPO_ROOT / "web" / "public" / "data"):
        cand = base / rel_path
        if cand.is_file():
            obj = json.loads(cand.read_text(encoding="utf-8"))
            _MEM[rel_path] = obj
            return obj
    cf = CACHE_DIR / rel_path
    if cf.is_file():
        obj = json.loads(cf.read_text(encoding="utf-8"))
        _MEM[rel_path] = obj
        return obj
    cf.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(f"{DATA_BASE_URL}/{rel_path}", headers={"User-Agent": f"{SERVER_NAME}/{SERVER_VERSION}"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        raw = resp.read().decode("utf-8")
    cf.write_text(raw, encoding="utf-8")
    obj = json.loads(raw)
    _MEM[rel_path] = obj
    return obj


def _portal() -> Dict[str, Any]:
    return _load_json("multimer_portal_data.json")


# =============================================================================
# 7 VERIFIED SCIENTIFIC TOOLS
# =============================================================================

def get_multimer_atlas_and_calibration() -> Dict[str, Any]:
    """Return proteome-wide multimer/PPI/DNA/PAE atlas coverage, empirical PAE calibration, and 8 permutation null FPRs."""
    p = _portal()
    return {
        "atlas": p["atlas"],
        "pae_calibration": p["pae_calibration"],
        "aggregate_calibration": p["aggregate_calibration"],
        "cohorts_perm_nulls": {k: {"single_gene": v["perm_null"], "coupled_ppi": v["ppi_perm_null"]} for k, v in p["cohorts"].items()},
    }


def compare_3way_flat_mono_quaternary() -> Dict[str, Any]:
    """Compare head-to-head discovery power across Flat (BBMR/BGMR-RE), Monomer 3D Spatial, Quaternary/Interface/PAE, and Coupled Cross-Gene PPIs."""
    p = _portal()
    return {
        "aggregate_power": p["aggregate_power"],
        "per_cohort": {
            k: {
                "benchmark": v["benchmark"],
                "n_ppi_tested": v["n_ppi_tested"],
                "n_ppi_sig_gt3": v.get("n_ppi_sig_gt3", 0),
                "max_observed_ppi_bf": v.get("max_observed_ppi_bf", 0.0),
                "n_ppi_tested": v.get("n_ppi_tested", 0),
                "n_ppi_sig_ge2": v["n_ppi_sig_ge2"],
                "n_ppi_beyond_mono_ge2": v["n_ppi_beyond_mono_ge2"],
                "n_ppi_synergistic_ge2": v["n_ppi_synergistic_ge2"],
            }
            for k, v in p["cohorts"].items()
        },
    }


def search_quaternary_interface_discoveries(
    trait: Optional[str] = None,
    gene: Optional[str] = None,
    channel: Optional[str] = None,
    interchain_only: bool = False,
    min_beyond_mono_bf: float = -99.0,
    rescued_vs_mono_only: bool = False,
    limit: int = 25,
) -> Dict[str, Any]:
    """Search the 8 multimer/PPI-only discoveries (best_multimer_bf > 3.0 & solo Flat <= 3.0 & solo Mono 3D <= 3.0) across all 4 exome cohorts.

    Args:
        trait: Optional filter ('height', 'bipolar', 'ibd', 'epilepsy').
        gene: Optional gene symbol substring filter (e.g. 'DOT1L', 'CDAN1', 'TFDP2', 'DHDDS', 'FURIN', 'GLIS2', 'PTCH1', 'NELFA').
        channel: Optional channel filter ('Q1_Hetero_PPI', 'Q2_Homomer_Assembly', 'Q3_DNA_RNA', 'Q4_PAE_Domain').
        interchain_only: If true, return only the 5 inter-chain PPI/Homomer/Interface (Q1-Q3) discoveries.
        min_beyond_mono_bf: Minimum double-conditioned log10 BF beyond monomer 3D pockets (default -99).
        rescued_vs_mono_only: If true, keep only genes rescued vs monomer 3D baseline (all 8 qualify).
        limit: Maximum rows to return (default 25).
    """
    p = _portal()
    tq = trait.strip().lower() if trait else None
    gq = gene.strip().lower() if gene else None
    cq = channel.strip().lower() if channel else None
    rows = []
    for tk, lst in p.get("catalogs", {}).items():
        if tq and tq != tk.lower():
            continue
        for r in lst:
            if gq and gq not in str(r.get("gene_name", "")).lower():
                continue
            if cq and cq not in str(r.get("dominant_channel", "")).lower():
                continue
            if interchain_only and not bool(r.get("is_interchain_ppi")):
                continue
            bm = float(r.get("log10_BF_quat_beyond_mono") or 0.0)
            if bm < float(min_beyond_mono_bf):
                continue
            if rescued_vs_mono_only and not bool(r.get("quat_rescued_vs_mono")):
                continue
            item = dict(r)
            item["trait"] = tk
            rows.append(item)
    rows.sort(key=lambda x: (bool(x.get("is_interchain_ppi")), float(x.get("best_multimer_bf") or -99)), reverse=True)
    return {"bf_threshold": 3.0, "total_matching": len(rows), "items": rows[: max(1, min(int(limit), 100))]}


def search_coupled_ppi_complexes(
    trait: Optional[str] = None,
    gene: Optional[str] = None,
    source: Optional[str] = None,
    min_ppi_bf: float = 3.0,
    min_synergy: float = -99.0,
    both_chains_only: bool = False,
    limit: int = 25,
) -> Dict[str, Any]:
    """Search cross-gene coupled two-protein PPI interface complexes strictly at log10 BF > 3.0 (0 complexes exceed 3.0; max observed = 2.72 across 60,012 tested pairs).

    Args:
        trait: Optional filter ('height', 'bipolar', 'ibd', 'epilepsy').
        gene: Optional gene symbol matching either Chain A (gene1) or Chain B (gene2).
        source: Optional structural source ('PDB_exp' or 'AF_Multimer').
        min_ppi_bf: Minimum joint cross-chain log10 BF conditional on M7_A + M7_B (default 3.0).
        min_synergy: Minimum cross-chain synergy delta_synergy_log10BF (default -99).
        both_chains_only: If true, require concordant/active rare-variant drivers on BOTH facing chains.
        limit: Maximum complexes to return (default 25).
    """
    p = _portal()
    tq = trait.strip().lower() if trait else None
    gq = gene.strip().lower() if gene else None
    sq = source.strip().lower() if source else None
    rows = []
    for tk, lst in p.get("ppi_complex_catalogs", {}).items():
        if tq and tq != tk.lower():
            continue
        for r in lst:
            if gq and (gq not in str(r.get("gene1", "")).lower() and gq not in str(r.get("gene2", "")).lower()):
                continue
            if sq and sq not in str(r.get("source", "")).lower():
                continue
            if float(r.get("log10_BF_ppi_cond_m7") or -99) < float(min_ppi_bf):
                continue
            if float(r.get("delta_synergy_log10BF") or -99) < float(min_synergy):
                continue
            if both_chains_only and not (bool(r.get("both_chains_concordant")) or bool(r.get("both_chains_active"))):
                continue
            item = dict(r)
            item["trait"] = tk
            rows.append(item)
    rows.sort(key=lambda x: (float(x.get("log10_BF_ppi_beyond_mono") or -99), float(x.get("delta_synergy_log10BF") or -99)), reverse=True)
    return {
        "bf_threshold": 3.0,
        "total_matching": len(rows),
        "max_observed_ppi_bf": p.get("max_observed_ppi_bf", 2.72),
        "n_ppi_tested": p.get("n_ppi_tested", 60012),
        "items": rows[: max(1, min(int(limit), 100))],
    }


def list_available_3d_complexes(trait: Optional[str] = None, kind: Optional[str] = None) -> Dict[str, Any]:
    """List all exported multi-chain 3D biological assemblies, PDB IDs, pDockQ, contact bridges, and PAE heatmaps."""
    p = _portal()
    idx = list(p.get("structures_index", []))
    if trait:
        tq = trait.strip().lower()
        idx = [x for x in idx if str(x.get("trait", "")).lower() == tq]
    if kind:
        kq = kind.strip().lower()
        idx = [x for x in idx if str(x.get("kind", "")).lower() == kq]
    return {"count": len(idx), "complexes": idx}


def inspect_3d_multimer_complex(gene_or_id: str, trait: Optional[str] = None, top_mutations: int = 10) -> Dict[str, Any]:
    """Inspect a spotlight 3D biological assembly with Chain A/B geometry, contact bridges, PAE domains, and top driving mutations.

    Args:
        gene_or_id: Spotlight ID or gene symbol (matches gene1 or gene2).
        trait: Optional trait filter ('height', 'bipolar', 'ibd', 'epilepsy').
        top_mutations: Maximum driving interface mutations to return (default 10).
    """
    p = _portal()
    q = gene_or_id.strip().lower()
    tq = trait.strip().lower() if trait else None
    matches = [
        x for x in p.get("structures_index", [])
        if (q == str(x.get("id", "")).lower() or q == str(x.get("gene1", "")).lower() or q == str(x.get("gene2", "")).lower())
        and (not tq or str(x.get("trait", "")).lower() == tq)
    ]
    if not matches:
        return {"found": False, "query": gene_or_id, "available_count": len(p.get("structures_index", []))}
    entry = matches[0]
    rel = entry["file"].replace("data/", "", 1)
    c3d = _load_json(rel)
    vars_if = sorted([v for v in c3d.get("variants", []) if v.get("in_interface")], key=lambda v: float(v.get("magnitude") or 0.0), reverse=True)
    return {
        "found": True,
        "id": c3d["id"],
        "kind": c3d["kind"],
        "trait": c3d["trait"],
        "group": c3d["group"],
        "gene1": c3d["gene1"],
        "gene2": c3d["gene2"],
        "pdb_id": c3d["pdb_id"],
        "pdb_source": c3d["pdb_source"],
        "pDockQ": c3d.get("pDockQ"),
        "chain_b_type": c3d.get("chain_b_type"),
        "n_chain_a_pts": len(c3d.get("chain_a_coords", [])),
        "n_chain_b_pts": len(c3d.get("chain_b_coords", [])),
        "n_contact_bridges": len(c3d.get("contact_bridges", [])),
        "has_real_pae_heatmap": c3d.get("pae_heatmap") is not None,
        "metrics": c3d.get("metrics"),
        "top_interface_mutations": vars_if[: max(1, min(int(top_mutations), 25))],
    }


def compute_pae_weighted_distance_demo(
    d_euclidean_A: float,
    pae_A: float,
    u_chain_a: float = 2.6,
    i_chain_a: float = 1.0,
    u_chain_b: float = 2.4,
    i_chain_b: float = 1.0,
) -> Dict[str, Any]:
    """Compute exact PAE-weighted 3D distance D_PAE = sqrt(d^2 + PAE^2), PAE-gated interface weight, and cross-chain Schur synergy.

    Args:
        d_euclidean_A: 3D Euclidean C-beta distance in Angstroms.
        pae_A: AlphaFold v6 symmetrized Predicted Aligned Error in Angstroms.
        u_chain_a: Single-chain Schur score U_A on Chain A interface.
        i_chain_a: Single-chain Fisher information I_A on Chain A interface.
        u_chain_b: Single-chain Schur score U_B on Chain B interface.
        i_chain_b: Single-chain Fisher information I_B on Chain B interface.
    """
    d_e = max(0.0, float(d_euclidean_A))
    pae = max(0.0, float(pae_A))
    d_pae = math.hypot(d_e, pae)
    w_euc = math.exp(-0.5 * (d_e / 9.0) ** 2)
    w_pae = math.exp(-0.5 * (d_pae / 9.0) ** 2)
    psi_iface = math.exp(-0.5 * (d_e / 6.0) ** 2) * math.exp(-0.5 * (pae / 8.0) ** 2)

    scales = (0.25, 0.50, 1.00)
    ln10 = math.log(10.0)
    def bma_bf(U: float, I: float) -> float:
        vals = [0.5 * ((U * U) / (I + 1.0 / (s * s)) - math.log(1.0 + s * s * I)) for s in scales]
        m = max(vals)
        lse = m + math.log(sum(math.exp(v - m) for v in vals) / len(vals))
        return lse / ln10

    bf_a = bma_bf(float(u_chain_a), max(1e-6, float(i_chain_a)))
    bf_b = bma_bf(float(u_chain_b), max(1e-6, float(i_chain_b)))
    bf_joint = bma_bf(float(u_chain_a) + float(u_chain_b), max(1e-6, float(i_chain_a) + float(i_chain_b)))
    synergy = bf_joint - max(bf_a, bf_b)
    return {
        "d_euclidean_A": round(d_e, 3),
        "pae_A": round(pae, 3),
        "D_PAE_A": round(d_pae, 3),
        "kernel_raw_euclidean_sigma9": round(w_euc, 4),
        "kernel_pae_weighted_sigma9": round(w_pae, 4),
        "linker_artifact_suppression_ratio": round(w_euc / max(w_pae, 1e-9), 2),
        "pae_gated_interface_proximity": round(psi_iface, 4),
        "coupled_ppi_schur_demo": {
            "log10_BF_chain_A": round(bf_a, 4),
            "log10_BF_chain_B": round(bf_b, 4),
            "log10_BF_joint_PPI": round(bf_joint, 4),
            "delta_synergy_log10BF": round(synergy, 4),
            "synergistic_rescue": bf_joint >= 2.0 and max(bf_a, bf_b) < 2.0,
        },
    }


RESOURCES: Dict[str, Dict[str, Any]] = {
    "paper://multimer-interface-metaregression/summary": {
        "name": "Multimer Atlas, PAE Calibration & 3-Way Power Summary",
        "mimeType": "application/json",
        "description": "Proteome-wide PDBe-KB/BioLiP2/HuMap/DPAM/PAE coverage and Flat vs Monomer vs Quaternary power lift.",
        "loader": lambda: {k: _portal()[k] for k in ("atlas", "pae_calibration", "aggregate_power")},
    },
    "paper://multimer-interface-metaregression/permutation-nulls": {
        "name": "8 Full-Exome & Full-Interactome Permutation Null Audits",
        "mimeType": "application/json",
        "description": "Empirical calibration across all 4 cohorts for single-gene quaternary and cross-gene coupled PPI models.",
        "loader": lambda: {
            "aggregate": _portal()["aggregate_calibration"],
            "cohorts": {k: {"single_gene": v["perm_null"], "coupled_ppi": v["ppi_perm_null"]} for k, v in _portal()["cohorts"].items()},
        },
    },
    "paper://multimer-interface-metaregression/coupled-ppi-complexes": {
        "name": "Top Cross-Gene Coupled Two-Protein PPI Discoveries",
        "mimeType": "application/json",
        "description": "Top heteromeric human PPI interfaces with concordant/synergistic rare-variant enrichment across both chains.",
        "loader": lambda: search_coupled_ppi_complexes(min_ppi_bf=3.0, limit=50),
    },
    "paper://multimer-interface-metaregression/manuscript-links": {
        "name": "Portal, Video & Code Links",
        "mimeType": "application/json",
        "description": "Canonical URLs for the interactive 3D multimer portal, video, and repository.",
        "loader": lambda: {
            "portal_url": PORTAL_URL,
            "repository_url": REPO_URL,
            "video_url": f"{PORTAL_URL}video/multimer_interface_3b1b_explainer.mp4",
        },
    },
}

PROMPTS: Dict[str, Dict[str, Any]] = {
    "audit_ppi_signals_beyond_monomer": {
        "description": "Identify the strongest heteromeric PPI, homomer, DNA/RNA, and PAE-domain signals strictly beyond monomer 3D spatial models.",
        "arguments": [{"name": "trait", "description": "Trait ('height', 'bipolar', 'ibd', 'epilepsy', or empty for all)", "required": False}],
        "builder": lambda args: (
            f"Call `search_quaternary_interface_discoveries(trait={args.get('trait')!r}, min_beyond_mono_bf=1.5, limit=20)` "
            f"and `search_coupled_ppi_complexes(trait={args.get('trait')!r}, min_ppi_bf=2.0, both_chains_only=True, limit=15)`. "
            "Highlight the biological assemblies and facing-chain PPIs missed by standard flat and monomer 3D pocket meta-regression."
        ),
    },
    "inspect_biological_assembly": {
        "description": "Build a 3D multimer, PAE rigid-domain, and rare-variant dossier for any highlighted protein complex.",
        "arguments": [{"name": "gene", "description": "Gene symbol (e.g., FGFR3, RUNX2, GRIN1, PTPN11, NOD2)", "required": True}],
        "builder": lambda args: (
            f"Call `inspect_3d_multimer_complex(gene_or_id='{args.get('gene', 'FGFR3')}')` and "
            f"`search_coupled_ppi_complexes(gene='{args.get('gene', 'FGFR3')}', min_ppi_bf=1.0)`. "
            "Summarize the experimental PDB / AF-Multimer interface, PAE domain architecture, and driving alleles on both chains."
        ),
    },
    "verify_pae_and_null_calibration": {
        "description": "Audit the empirical AlphaFold v6 PAE domain calibration and all 8 permutation nulls.",
        "arguments": [],
        "builder": lambda args: (
            "Call `get_multimer_atlas_and_calibration()` and `compare_3way_flat_mono_quaternary()` to report "
            "exact intra-domain vs cross-domain PAE separation, linker-artifact rates, 8-null FPRs, and 3-way power lift."
        ),
    },
}

TOOLS: Dict[str, Callable[..., Any]] = {
    "get_multimer_atlas_and_calibration": get_multimer_atlas_and_calibration,
    "compare_3way_flat_mono_quaternary": compare_3way_flat_mono_quaternary,
    "search_quaternary_interface_discoveries": search_quaternary_interface_discoveries,
    "search_coupled_ppi_complexes": search_coupled_ppi_complexes,
    "list_available_3d_complexes": list_available_3d_complexes,
    "inspect_3d_multimer_complex": inspect_3d_multimer_complex,
    "compute_pae_weighted_distance_demo": compute_pae_weighted_distance_demo,
}


def _py_type_to_schema(ann: Any) -> Dict[str, Any]:
    s = str(ann)
    if ann is bool or "bool" in s:
        return {"type": "boolean"}
    if ann is int or ("int" in s and "float" not in s):
        return {"type": "integer"}
    if ann is float or "float" in s:
        return {"type": "number"}
    return {"type": "string"}


def _tool_descriptor(name: str, fn: Callable[..., Any]) -> Dict[str, Any]:
    sig = inspect.signature(fn)
    props: Dict[str, Any] = {}
    req: List[str] = []
    for pname, param in sig.parameters.items():
        props[pname] = _py_type_to_schema(param.annotation)
        if param.default is inspect.Parameter.empty:
            req.append(pname)
        elif param.default is not None:
            props[pname]["default"] = param.default
    doc = (inspect.getdoc(fn) or "").strip()
    return {
        "name": name,
        "description": doc.splitlines()[0] if doc else name,
        "inputSchema": {"type": "object", "properties": props, "required": req},
    }


def _handle_rpc(msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    method, req_id, params = msg.get("method"), msg.get("id"), (msg.get("params") or {})
    if method == "notifications/initialized":
        return None
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "initialize":
        return {
            "jsonrpc": "2.0", "id": req_id,
            "result": {
                "protocolVersion": params.get("protocolVersion", PROTOCOL_VERSION),
                "capabilities": {"tools": {}, "resources": {}, "prompts": {}},
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            },
        }
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": [_tool_descriptor(n, fn) for n, fn in TOOLS.items()]}}
    if method == "tools/call":
        tname = params.get("name")
        if tname not in TOOLS:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unknown tool: {tname}"}}
        try:
            res = TOOLS[tname](**(params.get("arguments") or {}))
            return {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": json.dumps(res, indent=2)}], "isError": False}}
        except Exception as exc:
            return {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": f"Tool error: {exc}"}], "isError": True}}
    if method == "resources/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"resources": [{"uri": u, "name": m["name"], "mimeType": m["mimeType"], "description": m["description"]} for u, m in RESOURCES.items()]}}
    if method == "resources/read":
        uri = params.get("uri")
        if uri not in RESOURCES:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": f"Unknown resource: {uri}"}}
        m = RESOURCES[uri]
        val = m["loader"]()
        text = val if isinstance(val, str) else json.dumps(val, indent=2)
        return {"jsonrpc": "2.0", "id": req_id, "result": {"contents": [{"uri": uri, "mimeType": m["mimeType"], "text": text}]}}
    if method == "prompts/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"prompts": [{"name": k, "description": v["description"], "arguments": v["arguments"]} for k, v in PROMPTS.items()]}}
    if method == "prompts/get":
        pname = params.get("name")
        if pname not in PROMPTS:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": f"Unknown prompt: {pname}"}}
        text = PROMPTS[pname]["builder"](params.get("arguments") or {})
        return {"jsonrpc": "2.0", "id": req_id, "result": {"description": PROMPTS[pname]["description"], "messages": [{"role": "user", "content": {"type": "text", "text": text}}]}}
    if req_id is None:
        return None
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}


def _run_stdio_loop() -> None:
    buf_in, buf_out = sys.stdin.buffer, sys.stdout.buffer
    while True:
        line = buf_in.readline()
        if not line:
            break
        stripped = line.strip()
        if not stripped:
            continue
        use_cl = False
        if stripped.lower().startswith(b"content-length:"):
            use_cl = True
            length = int(stripped.split(b":", 1)[1].strip())
            while True:
                hdr = buf_in.readline()
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
            body = buf_in.read(length)
        else:
            body = stripped
        try:
            msg = json.loads(body.decode("utf-8"))
        except Exception:
            continue
        resp = _handle_rpc(msg)
        if resp is not None:
            payload = json.dumps(resp).encode("utf-8")
            buf_out.write((f"Content-Length: {len(payload)}\r\n\r\n".encode("ascii") + payload) if use_cl else (payload + b"\n"))
            buf_out.flush()


def _run_self_test() -> Dict[str, Any]:
    cal = get_multimer_atlas_and_calibration()
    assert cal["atlas"]["n_proteins_any_interface"] >= 7000
    assert cal["atlas"]["n_total_bidirectional_ppi_pairs"] >= 9000
    c3d = list_available_3d_complexes()
    assert c3d["count"] == 8, f"Expected 8 multimer-only complexes, got {c3d['count']}"
    sample_id = c3d["complexes"][0]["id"]
    insp = inspect_3d_multimer_complex(sample_id)
    assert insp["found"] is True
    q_all = search_quaternary_interface_discoveries()
    assert q_all["total_matching"] == 8
    q_ic = search_quaternary_interface_discoveries(interchain_only=True)
    assert q_ic["total_matching"] == 5
    demo = compute_pae_weighted_distance_demo(10.0, 22.0, 6.28, 4.0, 6.56, 4.0)
    assert demo["D_PAE_A"] > 24.0
    assert demo["coupled_ppi_schur_demo"]["synergistic_rescue"] is True
    return {
        "server": SERVER_NAME,
        "status": "PASSED",
        "checks": {
            "proteins_with_interfaces": cal["atlas"]["n_proteins_any_interface"],
            "bidirectional_ppi_pairs": cal["atlas"]["n_total_bidirectional_ppi_pairs"],
            "multimer_only_discoveries_gt3": q_all["total_matching"],
            "interchain_ppi_discoveries_gt3": q_ic["total_matching"],
            "complexes_3d": c3d["count"],
            "sample_complex": sample_id,
            "pae_demo_D_PAE_A": demo["D_PAE_A"],
            "synergy_demo_log10BF": demo["coupled_ppi_schur_demo"]["delta_synergy_log10BF"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Multimer, PPI/DNA Interface & PAE-Weighted 3D Spatial Meta-Regression Paper2Agent MCP server.")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--describe", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(_run_self_test(), indent=2))
        return
    if args.describe:
        print(json.dumps({
            "server": SERVER_NAME, "version": SERVER_VERSION,
            "tools": [_tool_descriptor(n, fn) for n, fn in TOOLS.items()],
            "resources": list(RESOURCES.keys()),
            "prompts": list(PROMPTS.keys()),
        }, indent=2))
        return
    _run_stdio_loop()


if __name__ == "__main__":
    main()
