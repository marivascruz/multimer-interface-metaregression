#!/usr/bin/env python3
"""
Step 6: Verify multimer_interface_mcp.py over live JSON-RPC 2.0 stdio and publish
paper2agent/metadata.json, USAGE.md, VALIDATION.md, and llms.txt into both repo root
and web/public/.
"""
from __future__ import annotations

import datetime
import json
import os
import shutil
import subprocess
import sys

ROOT = "/Users/bonanza/.gemini/antigravity/scratch/multimer-interface-metaregression"
MCP = f"{ROOT}/paper2agent/src/multimer_interface_mcp.py"
SITE_ID = "multimer-interface-metaregression"
SERVER_NAME = "multimer-interface-metaregression-paper2agent"
PORTAL = f"https://marivascruz.github.io/{SITE_ID}/"
REPO = f"https://github.com/marivascruz/{SITE_ID}"
RAW_MCP = f"https://raw.githubusercontent.com/marivascruz/{SITE_ID}/main/paper2agent/src/multimer_interface_mcp.py"
PDF_URL = f"{PORTAL}docs/multimer_interface_metaregression_manuscript.pdf"


def rpc_call(proc: subprocess.Popen, payload: dict) -> dict:
    proc.stdin.write((json.dumps(payload) + "\n").encode("utf-8"))
    proc.stdin.flush()
    line = proc.stdout.readline()
    return json.loads(line.decode("utf-8"))


def main():
    py = sys.executable
    st_out = subprocess.check_output([py, MCP, "--self-test"]).decode("utf-8")
    st_js = json.loads(st_out)
    assert st_js["status"] == "PASSED"
    print(f"[MCP Self-Test] {json.dumps(st_js, indent=2)}", flush=True)

    proc = subprocess.Popen([py, MCP], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        r_init = rpc_call(proc, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}})
        assert r_init["result"]["serverInfo"]["name"] == SERVER_NAME
        r_tools = rpc_call(proc, {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        tools = r_tools["result"]["tools"]
        r_res = rpc_call(proc, {"jsonrpc": "2.0", "id": 3, "method": "resources/list", "params": {}})
        resources = r_res["result"]["resources"]
        r_pr = rpc_call(proc, {"jsonrpc": "2.0", "id": 4, "method": "prompts/list", "params": {}})
        prompts = r_pr["result"]["prompts"]

        # 4 live tool calls over JSON-RPC 2.0 stdio
        live_calls = [
            ("get_multimer_atlas_and_calibration", {}),
            ("compare_3way_flat_mono_quaternary", {}),
            ("search_coupled_ppi_complexes", {"min_ppi_bf": 1.8, "limit": 5}),
            ("compute_pae_weighted_distance_demo", {"d_euclidean_A": 10.0, "pae_A": 22.0}),
        ]
        for idx, (tn, args) in enumerate(live_calls, start=10):
            rc = rpc_call(proc, {"jsonrpc": "2.0", "id": idx, "method": "tools/call", "params": {"name": tn, "arguments": args}})
            assert rc["result"]["isError"] is False, f"Tool {tn} failed: {rc}"
        print(f"[MCP Stdio RPC] Verified {len(tools)} tools, {len(resources)} resources, {len(prompts)} prompts, {len(live_calls)} live tool calls!", flush=True)
    finally:
        proc.terminate()
        proc.wait(timeout=5)

    now_iso = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    meta = {
        "schema": "paper2agent/v1",
        "site_id": SITE_ID,
        "server_name": SERVER_NAME,
        "version": "1.0.0",
        "protocol": "MCP (JSON-RPC 2.0 over stdio)",
        "protocol_version": "2024-11-05",
        "paper": {
            "title": "Biological Assemblies, PPI/DNA Interfaces, and PAE-Weighted 3D Spatial Bayesian Meta-Regression Reveal Quaternary Disease Signals Beyond Monomer Models",
            "authors": ["Manuel A. Rivas"],
            "affiliation": "Department of Biomedical Data Science, Stanford University",
            "preprint_id": None,
            "manuscript_pdf_url": PDF_URL,
            "portal_url": PORTAL,
            "repository_url": REPO,
            "package_url": REPO,
        },
        "entrypoint": {
            "language": "python3",
            "script": "paper2agent/src/multimer_interface_mcp.py",
            "raw_script_url": RAW_MCP,
            "zero_dependency_stdlib": True,
            "claude_mcp_add": f"claude mcp add {SERVER_NAME} --scope user -- python3 /path/to/{SITE_ID}/paper2agent/src/multimer_interface_mcp.py",
            "one_line_remote_install": (
                f"mkdir -p ~/.rivas-paper2agent && curl -fsSL {RAW_MCP} -o ~/.rivas-paper2agent/multimer_interface_mcp.py "
                f"&& claude mcp add {SERVER_NAME} --scope user -- python3 ~/.rivas-paper2agent/multimer_interface_mcp.py"
            ),
        },
        "capabilities": {
            "tools": [{"name": t["name"], "description": t["description"]} for t in tools],
            "resources": [{"uri": r["uri"], "name": r["name"], "mimeType": r["mimeType"]} for r in resources],
            "prompts": [{"name": p["name"], "description": p["description"]} for p in prompts],
        },
        "sample_prompts": [
            "Identify the top heteromeric PPI and homomer biological-assembly signals strictly beyond monomer 3D pockets across Epilepsy, IBD, Bipolar, and Standing Height.",
            "List cross-gene coupled two-protein PPI complexes with concordant rare-variant drivers on BOTH facing chains.",
            "Inspect a flagship multi-chain 3D biological assembly and its real AlphaFold v6 PAE domain matrix.",
            "Compute how PAE-weighted distance suppresses a phantom 10 A cross-linker contact with PAE = 22 A.",
        ],
        "validation": {
            "status": "PASSED",
            "verified_at": now_iso,
            "self_test_checks": st_js["checks"],
            "verified_rpc_calls": len(live_calls),
        },
    }

    os.makedirs(f"{ROOT}/paper2agent", exist_ok=True)
    os.makedirs(f"{ROOT}/web/public/paper2agent", exist_ok=True)
    with open(f"{ROOT}/paper2agent/metadata.json", "w") as f:
        json.dump(meta, f, indent=2)
    shutil.copy2(f"{ROOT}/paper2agent/metadata.json", f"{ROOT}/web/public/paper2agent/metadata.json")

    usage = f"""# Paper2Agent MCP Usage — {SERVER_NAME}

## One-Line Claude Code Setup
```bash
{meta['entrypoint']['one_line_remote_install']}
```

## Claude Desktop / Cursor / Antigravity `mcpServers` JSON
```json
{{
  "mcpServers": {{
    "{SERVER_NAME}": {{
      "command": "python3",
      "args": ["~/.rivas-paper2agent/multimer_interface_mcp.py"]
    }}
  }}
}}
```

## Tools ({len(tools)})
""" + "\n".join(f"- `{t['name']}()` — {t['description']}" for t in tools) + "\n"
    with open(f"{ROOT}/paper2agent/USAGE.md", "w") as f:
        f.write(usage)

    val = f"""# Paper2Agent MCP Validation Report

- **Server:** `{SERVER_NAME}` (`v1.0.0`)
- **Verified At:** `{now_iso}`
- **Status:** `PASSED`
- **Live JSON-RPC 2.0 Stdio Checks:** `initialize`, `tools/list` ({len(tools)}), `resources/list` ({len(resources)}), `prompts/list` ({len(prompts)}), and `{len(live_calls)}` live `tools/call` executions.

```json
{json.dumps(st_js, indent=2)}
```
"""
    with open(f"{ROOT}/paper2agent/VALIDATION.md", "w") as f:
        f.write(val)

    llms = f"""# Biological Assemblies, PPI/DNA Interfaces & PAE-Weighted 3D Spatial Meta-Regression

> Interactive multi-chain 3D biological assembly portal, 1080p 3Blue1Brown video, 11-page research manuscript, and verified Paper2Agent MCP server (Rivas Lab, Stanford University).

- Live Portal: {PORTAL}
- Research Manuscript PDF: {PDF_URL}
- 1080p 3Blue1Brown Video: {PORTAL}video/multimer_interface_3b1b_explainer.mp4
- Paper2Agent Metadata: {PORTAL}paper2agent/metadata.json
- Standalone MCP Server (zero-dependency Python stdlib): {RAW_MCP}
- GitHub Repository: {REPO}

## One-Line Claude Code Registration
```bash
{meta['entrypoint']['one_line_remote_install']}
```
"""
    with open(f"{ROOT}/llms.txt", "w") as f:
        f.write(llms)
    shutil.copy2(f"{ROOT}/llms.txt", f"{ROOT}/web/public/llms.txt")
    print("[Step 6 COMPLETE] Verified MCP server and published metadata.json, USAGE.md, VALIDATION.md, llms.txt!", flush=True)


if __name__ == "__main__":
    main()
