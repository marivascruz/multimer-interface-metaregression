# Biological Assemblies, PPI/DNA Interfaces & PAE-Weighted 3D Spatial Bayesian Meta-Regression (`q-sBBMR`, `q-sBGMR-RE`, `ppi-sBBMR`, `ppi-sBGMR-RE`)

[![Interactive 3D Portal](https://img.shields.io/badge/Interactive_3D_Portal-Live-0d9488?style=flat-square)](https://marivascruz.github.io/multimer-interface-metaregression/)
[![Technical Writeup PDF](https://img.shields.io/badge/Technical_Writeup-PDF-8c1515?style=flat-square)](https://marivascruz.github.io/multimer-interface-metaregression/paper/multimer_interface_technical_writeup.pdf)
[![Paper2Agent MCP](https://img.shields.io/badge/Paper2Agent_MCP-7_Tools_Verified-7c3aed?style=flat-square)](https://marivascruz.github.io/#paper2agent)

> **Rivas Lab · Department of Biomedical Data Science, Stanford University**  
> **Live Portal, 8 Multimer/PPI-Only 3D Assemblies (`log10 BF > 3`, Missed by Solo-Gene Scans) & 3Blue1Brown Video:** https://marivascruz.github.io/multimer-interface-metaregression/  
> **Technical Writeup (PDF with Figures):** https://marivascruz.github.io/multimer-interface-metaregression/paper/multimer_interface_technical_writeup.pdf (`manuscript/multimer_interface_technical_writeup.tex`)

## Overview

Monomeric 3D spatial meta-regression misses two major axes of human proteome structure:
1. **Multimeric Biological Assemblies & Interfaces:** Solvent-exposed heteromeric protein–protein interaction (PPI), homomeric symmetry-wall, and protein–DNA/RNA binding surfaces often lack deep monomeric cavities and span *two independent genes*.
2. **Inter-Domain Flexibility (Predicted Aligned Error, PAE):** Raw Euclidean spheres on AlphaFold monomers falsely pool variants across uncoupled flexible linkers ($\mathrm{PAE} > 15\,\text{\AA}$).

This repository implements **Quaternary & PAE-Weighted 3D Spatial Bayesian Meta-Regression** across both **single-gene double-conditioned models** (`q-sBBMR`, `q-sBGMR-RE`) and **coupled cross-gene two-protein PPI interface models** (`ppi-sBBMR`, `ppi-sBGMR-RE`), benchmarked head-to-head across 1.1 million human exomes spanning **Standing Height** ($N = 826{,}066$ WES), **Bipolar Disorder** (`BipEx v2`), **Inflammatory Bowel Disease** (`IBD / CD / UC`), and **Epilepsy** (`Epi25`).

## Key Verified Results

- **Human Quaternary & PAE Atlas:** **8,072** interface-resolved human proteins (**6,702** heteromeric PPI, **3,456** homomers, **614** DNA, **697** RNA, **728** peptide), **9,793** bidirectional heteromeric PPI pairs (**8,293** experimental PDB + **1,500** novel AlphaFold-Multimer complexes with zero experimental PDB structure), **45,873** DPAM/ECOD rigid domains across **19,328** proteins (**9,715** multi-domain), and **899** exact full $L \times L$ AlphaFold v6 PAE matrices.
- **Empirical PAE Calibration (837 Real Full-PAE Proteins, 1,047,008 Close Pairs $\le 15\,\text{\AA}$):** 4.0× median PAE separation between intra-domain (`4.0 Å`) and cross-domain (`16.0 Å`) pairs; **86.11%** of docked cross-domain contacts are rigidly coupled ($\mathrm{PAE} \le 6\,\text{\AA}$) vs **5.72%** uncoupled phantom linkers ($\mathrm{PAE} > 15\,\text{\AA}$, mean `24.4 Å`), attenuated $>20\times$ by $D^{\mathrm{PAE}}_{r,s} = \sqrt{d_{r,s}^2 + \overline{\mathrm{PAE}}_{r,s}^2}$.
- **Strict Multimer-Only Permutation Calibration at $\log_{10}\mathrm{BF} > 3$:**
  - Multimer-only permutation nulls across 4 cohorts (`best_multimer_bf > 3.0` AND `solo flat <= 3.0` AND `solo mono 3D <= 3.0`): **`1 / 71,268` (`FPR = 0.0014%`)** — `0/19,009` Height, `0/18,035` Bipolar, `0/17,191` Epilepsy, `1/17,033` IBD.
  - Double-conditioned beyond-monomer permutation nulls: **`0 / 65,303` (`0.0000%`)**; cross-gene coupled PPI interactome nulls: **`0 / 30,397` (`0.0000%`)**.
- **8 Strictly Multimer/PPI-Only Discoveries ($\log_{10}\mathrm{BF}_{\text{multimer}} > 3$, Solo Flat $\le 3$ & Solo Monomer 3D $\le 3$):**
  - **5 Inter-Chain PPI / Homomer / Peptide-Interface (`Q1–Q3`):**
    1. **Standing Height — `DOT1L ↔ Histone H4 (P62799)`** (`Q1_Hetero_PPI`, PDB `6NJ9`, 12 bridges): Solo Flat `−0.42`, Solo Mono 3D `+1.80` → **Multimer `Q1 = +3.76`**.
    2. **IBD (Crohn's Disease) — `CDAN1 ↔ CDAN1 (Homomer)`** (`Q2_Homomer_Assembly`, PDB `9CVC`, 22 bridges): Solo Flat `−0.41`, Solo Mono 3D `−0.01` → **Multimer `Q2 = +3.70`**.
    3. **IBD — `TFDP2 ↔ E2F2`** (`Q1_Hetero_PPI`, AlphaFold-Multimer `Q14209-Q14188`, 22 bridges): Solo Flat `+1.01`, Solo Mono 3D `+0.95` → **Multimer `Q1 = +3.33`**.
    4. **Epilepsy (GGE) — `DHDDS ↔ NUS1`** (`Q1_Hetero_PPI`, PDB `7PAX`, 22 bridges): Solo Flat `+1.81`, Solo Mono 3D `+1.62` → **Multimer `Q1 = +3.01`**.
    5. **Standing Height — `FURIN` (Peptide-Binding Interface)** (`Q3_DNA_RNA`, `AF-P09958-F1-v6`): Solo Flat `+0.83`, Solo Mono 3D `+1.14` → **Multimer `Q3 = +3.05`**.
  - **3 PAE Rigid-Domain / Inter-Domain Latch (`Q4`):**
    6. **Standing Height — `GLIS2`** (`PAE-Coupled Inter-Domain Latch`): Solo Flat `+1.38`, Solo Mono 3D `+2.31` → **Multimer `+7.23`**.
    7. **Standing Height — `PTCH1`** (`PAE Rigid Domain 2/4`): Solo Flat `−0.69`, Solo Mono 3D `+1.52` → **Multimer `+4.07`**.
    8. **Standing Height — `NELFA`** (`PAE-Coupled Inter-Domain Latch`): Solo Flat `+0.64`, Solo Mono 3D `+1.28` → **Multimer `+3.64`**.
- **Coupled Cross-Gene PPI Audit at $\log_{10}\mathrm{BF} > 3$:** **0** complexes out of `60,012` tested pass strict $\log_{10}\mathrm{BF} > 3.0$ (strongest observed coupled PPI: `2.72`; reported transparently with `0 / 30,397` interactome permutation FPs).

## Paper2Agent MCP Server (Zero Dependencies)

Query all 8 multimer-only `log10 BF > 3` 3D assemblies (`4` multi-chain PDB/AF-Multimer complexes + `8/8` real AFv6 PAE heatmaps), PAE calibration statistics, and closed-form PAE/Schur-complement calculators directly from Claude Code, Cursor, Gemini CLI, Windsurf, or Antigravity:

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
docs/           # Built static GitHub Pages bundle (interactive site, 8 multimer-only 3D complexes, 1080p video)
```
