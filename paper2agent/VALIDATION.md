# Paper2Agent MCP Validation Report

- **Server:** `multimer-interface-metaregression-paper2agent` (`v1.0.0`)
- **Verified At:** `2026-12-06T05:25:43Z`
- **Status:** `PASSED`
- **Live JSON-RPC 2.0 Stdio Checks:** `initialize`, `tools/list` (7), `resources/list` (4), `prompts/list` (3), and `4` live `tools/call` executions.

```json
{
  "server": "multimer-interface-metaregression-paper2agent",
  "status": "PASSED",
  "checks": {
    "proteins_with_interfaces": 8072,
    "bidirectional_ppi_pairs": 9793,
    "complexes_3d": 56,
    "sample_complex": "height_ppi_PTH_PTH1R",
    "pae_demo_D_PAE_A": 24.166,
    "synergy_demo_log10BF": 1.9101
  }
}
```
