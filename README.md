# Biological Assemblies, PPI/DNA Interfaces & PAE-Weighted 3D Spatial Bayesian Meta-Regression (`q-sBBMR`, `q-sBGMR-RE`, `ppi-sBBMR`, `ppi-sBGMR-RE`)

[![Interactive 3D Portal](https://img.shields.io/badge/Interactive_3D_Portal-Live-0d9488?style=flat-square)](https://marivascruz.github.io/multimer-interface-metaregression/)
[![Paper2Agent MCP](https://img.shields.io/badge/Paper2Agent_MCP-7_Tools_Verified-7c3aed?style=flat-square)](https://marivascruz.github.io/#paper2agent)

> **Rivas Lab · Department of Biomedical Data Science, Stanford University**  
> **Live Portal, 36 Interactive Multi-Chain 3D Complexes (`log10 BF > 3`) & 3Blue1Brown Video:** https://marivascruz.github.io/multimer-interface-metaregression/

## Overview

Monomeric 3D spatial meta-regression misses two major axes of human proteome structure:
1. **Multimeric Biological Assemblies & Interfaces:** Solvent-exposed heteromeric protein–protein interaction (PPI), homomeric symmetry-wall, and protein–DNA/RNA binding surfaces often lack deep monomeric cavities and span *two independent genes*.
2. **Inter-Domain Flexibility (Predicted Aligned Error, PAE):** Raw Euclidean spheres on AlphaFold monomers falsely pool variants across uncoupled flexible linkers ($\mathrm{PAE} > 15\,\text{\AA}$).

This repository implements **Quaternary & PAE-Weighted 3D Spatial Bayesian Meta-Regression** across both **single-gene double-conditioned models** (`q-sBBMR`, `q-sBGMR-RE`) and **coupled cross-gene two-protein PPI interface models** (`ppi-sBBMR`, `ppi-sBGMR-RE`), benchmarked head-to-head across 1.1 million human exomes spanning **Standing Height** ($N = 826{,}066$ WES), **Bipolar Disorder** (`BipEx v2`), **Inflammatory Bowel Disease** (`IBD / CD / UC`), and **Epilepsy** (`Epi25`).

## Key Verified Results

- **Human Quaternary & PAE Atlas:** **8,072** interface-resolved human proteins (**6,702** heteromeric PPI, **3,456** homomers, **614** DNA, **697** RNA, **728** peptide), **9,793** bidirectional heteromeric PPI pairs (**8,293** experimental PDB + **1,500** novel AlphaFold-Multimer complexes with zero experimental PDB structure), **45,873** DPAM/ECOD rigid domains across **19,328** proteins (**9,715** multi-domain), and **899** exact full $L \times L$ AlphaFold v6 PAE matrices.
- **Empirical PAE Calibration (837 Real Full-PAE Proteins, 1,047,008 Close Pairs $\le 15\,\text{\AA}$):** 4.0× median PAE separation between intra-domain (`4.0 Å`) and cross-domain (`16.0 Å`) pairs; **86.11%** of docked cross-domain contacts are rigidly coupled ($\mathrm{PAE} \le 6\,\text{\AA}$) vs **5.72%** uncoupled phantom linkers ($\mathrm{PAE} > 15\,\text{\AA}$, mean `24.4 Å`), attenuated $>20\times$ by $D^{\mathrm{PAE}}_{r,s} = \sqrt{d_{r,s}^2 + \overline{\mathrm{PAE}}_{r,s}^2}$.
- **Strict Eight-Null Calibration at $\log_{10}\mathrm{BF} > 3$:**
  - Single-gene double-conditioned beyond-monomer permutation nulls (4 cohorts): **`0 / 65,303` (`FPR = 0.0000%`)** — `0/17,440` Height, `0/16,529` Bipolar, `0/15,665` IBD, `0/15,669` Epilepsy.
  - Cross-gene coupled PPI interactome permutation nulls (4 cohorts): **`0 / 30,397` (`FPR = 0.0000%`)** — `0/9,402` Height, `0/7,895` Bipolar, `0/6,854` IBD, `0/6,246` Epilepsy.
- **Strict Decisive ($\log_{10}\mathrm{BF} > 3$) Single-Gene Catalog:** **203** unique gene–trait hits (`201` Flat → `204` Monomer 3D → **`203`** Quaternary + PAE: **157** Height, **20** Epilepsy, **16** IBD, **10** Bipolar; **`+10`** rescued vs flat, **`+1`** rescued strictly beyond monomer 3D pockets [`GLIS2`], `11` with beyond-monomer gain $\ge 0.5$).
- **Coupled Cross-Gene PPI Audit at $\log_{10}\mathrm{BF} > 3$:** **0** complexes out of `60,012` tested pass strict $\log_{10}\mathrm{BF} > 3.0$ (strongest observed coupled PPI: `2.72`; reported transparently with `0 / 30,397` interactome permutation FPs).
- **36 Exported 3D Assemblies (`log10 BF > 3`):** `10` multi-chain PDB biological assemblies and `36/36` real AlphaFold v6 PAE heatmaps across Standing Height (`STC2`, `PAPPA`, `IGF1R`, `PCSK5`, `NPR2`, `PTPN11`, `ANGPTL2`, `UHRF1`, `GLIS2`, `SHOX`, `LOX`, `FGFR3`), Epilepsy (`KCNQ2`, `SCN1A`, `MIB2`, `NPRL3`, `IRF2BPL`, `STXBP1`, `GABRA1`, `DEPDC5`), IBD (`NOD2`, `PLCG1`, `SBNO2`, `IL10RA`, `CARMIL1`, `CSF2RB`, `TNFRSF6B`, `DNMT3A`), and Bipolar (`SHANK1`, `AKAP11`, `ATP2A2`, `EIF4A2`, `RB1CC1`, `RBM12`, `KDM5B`, `DOP1A`) with exact observed/Bayesian odds ratios and honest 3-way direction (`risk`/`protective`/`neutral`).

## Paper2Agent MCP Server (Zero Dependencies)

Query all 36 `log10 BF > 3` multi-chain 3D assemblies, PAE calibration statistics, and closed-form PAE/Schur-complement calculators directly from Claude Code, Cursor, Gemini CLI, Windsurf, or Antigravity:

```bash
python3 paper2agent/src/multimer_interface_mcp.py --self-test
python3 paper2agent/src/multimer_interface_mcp.py
```

Exposes **7 verified MCP tools**, **4 resources**, and **3 guided prompts**.

## Repository Structure

```text
src/            # Quaternary atlas loader, q-sBBMR/q-sBGMR-RE & ppi-sBBMR/ppi-sBGMR-RE engines
scripts/        # End-to-end data ingestion, 4-cohort + 8-null pipeline, 3D export, figures, video, MCP test
paper2agent/    # Zero-dependency JSON-RPC 2.0 MCP server, metadata.json & llms.txt
web/            # React + TypeScript + Tailwind + KaTeX + interactive multi-chain 3D viewer source
docs/           # Built static GitHub Pages bundle (interactive site, 36 >3 3D complexes, 1080p video)
```
