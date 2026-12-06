# Paper2Agent MCP Usage — multimer-interface-metaregression-paper2agent

## One-Line Claude Code Setup
```bash
mkdir -p ~/.rivas-paper2agent && curl -fsSL https://raw.githubusercontent.com/marivascruz/multimer-interface-metaregression/main/paper2agent/src/multimer_interface_mcp.py -o ~/.rivas-paper2agent/multimer_interface_mcp.py && claude mcp add multimer-interface-metaregression-paper2agent --scope user -- python3 ~/.rivas-paper2agent/multimer_interface_mcp.py
```

## Claude Desktop / Cursor / Antigravity `mcpServers` JSON
```json
{
  "mcpServers": {
    "multimer-interface-metaregression-paper2agent": {
      "command": "python3",
      "args": ["~/.rivas-paper2agent/multimer_interface_mcp.py"]
    }
  }
}
```

## Tools (7)
- `get_multimer_atlas_and_calibration()` — Return proteome-wide multimer/PPI/DNA/PAE atlas coverage, empirical PAE calibration, and 8 permutation null FPRs.
- `compare_3way_flat_mono_quaternary()` — Compare head-to-head discovery power across Flat (BBMR/BGMR-RE), Monomer 3D Spatial, Quaternary/Interface/PAE, and Coupled Cross-Gene PPIs.
- `search_quaternary_interface_discoveries()` — Search single-gene quaternary PPI, Homomer, DNA/RNA, and PAE-weighted 3D discoveries across all 4 exome cohorts.
- `search_coupled_ppi_complexes()` — Search cross-gene coupled two-protein PPI interface complexes (ppi-sBBMR & ppi-sBGMR-RE) across all 4 cohorts.
- `list_available_3d_complexes()` — List all exported multi-chain 3D biological assemblies, PDB IDs, pDockQ, contact bridges, and PAE heatmaps.
- `inspect_3d_multimer_complex()` — Inspect a spotlight 3D biological assembly with Chain A/B geometry, contact bridges, PAE domains, and top driving mutations.
- `compute_pae_weighted_distance_demo()` — Compute exact PAE-weighted 3D distance D_PAE = sqrt(d^2 + PAE^2), PAE-gated interface weight, and cross-chain Schur synergy.
