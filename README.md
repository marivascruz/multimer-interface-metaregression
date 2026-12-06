# Biological Assemblies, PPI/DNA Interfaces & PAE-Weighted 3D Spatial Bayesian Meta-Regression (`q-sBBMR`, `q-sBGMR-RE`, `ppi-sBBMR`, `ppi-sBGMR-RE`)

[![Interactive 3D Portal](https://img.shields.io/badge/Interactive_3D_Portal-Live-0d9488?style=flat-square)](https://marivascruz.github.io/multimer-interface-metaregression/)
[![Paper2Agent MCP](https://img.shields.io/badge/Paper2Agent_MCP-7_Tools_Verified-7c3aed?style=flat-square)](https://marivascruz.github.io/#paper2agent)
[![Manuscript PDF](https://img.shields.io/badge/Research_Article-PDF-0284c7?style=flat-square)](https://marivascruz.github.io/multimer-interface-metaregression/docs/multimer_interface_metaregression_manuscript.pdf)

> **Rivas Lab · Department of Biomedical Data Science, Stanford University**  
> **Live Portal, 56 Interactive Multi-Chain 3D Complexes & 3Blue1Brown Video:** https://marivascruz.github.io/multimer-interface-metaregression/

## Overview

Monomeric 3D spatial meta-regression misses two major axes of human proteome structure:
1. **Multimeric Biological Assemblies & Interfaces:** Solvent-exposed heteromeric protein–protein interaction (PPI), homomeric symmetry-wall, and protein–DNA/RNA binding surfaces often lack deep monomeric cavities and span *two independent genes*.
2. **Inter-Domain Flexibility (Predicted Aligned Error, PAE):** Raw Euclidean spheres on AlphaFold monomers falsely pool variants across uncoupled flexible linkers ($\mathrm{PAE} > 15\,\text{\AA}$).

This repository implements **Quaternary & PAE-Weighted 3D Spatial Bayesian Meta-Regression** across both **single-gene double-conditioned models** (`q-sBBMR`, `q-sBGMR-RE`) and **coupled cross-gene two-protein PPI interface models** (`ppi-sBBMR`, `ppi-sBGMR-RE`), benchmarked head-to-head across 1.1 million human exomes spanning **Standing Height** ($N = 826{,}066$ WES), **Bipolar Disorder** (`BipEx v2`), **Inflammatory Bowel Disease** (`IBD / CD / UC`), and **Epilepsy** (`Epi25`).

## Key Verified Results

- **Human Quaternary & PAE Atlas:** **8,072** interface-resolved human proteins (**6,702** heteromeric PPI, **3,456** homomers, **614** DNA, **697** RNA, **728** peptide), **9,793** bidirectional heteromeric PPI pairs (**8,293** experimental PDB + **1,500** novel AlphaFold-Multimer complexes with zero experimental PDB structure), **45,873** DPAM/ECOD rigid domains across **19,328** proteins (**9,715** multi-domain), and **899** exact full $L \times L$ AlphaFold v6 PAE matrices.
- **Empirical PAE Calibration (837 Real Full-PAE Proteins, 1,047,008 Close Pairs $\le 15\,\text{\AA}$):** 4.0× median PAE separation between intra-domain (`4.0 Å`) and cross-domain (`16.0 Å`) pairs; **86.11%** of docked cross-domain contacts are rigidly coupled ($\mathrm{PAE} \le 6\,\text{\AA}$) vs **5.72%** uncoupled phantom linkers ($\mathrm{PAE} > 15\,\text{\AA}$, mean `24.4 Å`), attenuated $>20\times$ by $D^{\mathrm{PAE}}_{r,s} = \sqrt{d_{r,s}^2 + \overline{\mathrm{PAE}}_{r,s}^2}$.
- **Strict Eight-Null Calibration:**
  - Single-gene double-conditioned beyond-monomer permutation nulls (4 cohorts): **`1 / 65,303` (`FPR = 0.0015%`)** — `0/17,440` Height, `0/16,529` Bipolar, `1/15,665` IBD, `0/15,669` Epilepsy.
  - Cross-gene coupled PPI interactome permutation nulls (4 cohorts): **`1 / 30,397` (`FPR = 0.0033%`)** — `1/9,402` Height, `0/7,895` Bipolar, `0/6,854` IBD, `0/6,246` Epilepsy.
- **3-Way Discovery Power Lift:** `317` (Standard Flat) → `331` (Monomer 3D Pocket) → **`342`** (Quaternary + PAE) unique gene–trait discoveries (**+38 rescued vs flat**, **+20 newly rescued strictly beyond monomer 3D pockets**).
- **Landmark Coupled Cross-Gene Two-Protein PPI Discoveries (9 Genome-Wide $\ge 2$, 28 Notable $\ge 1.5$):**
  - **Crohn's Disease (IBD):** `SYVN1 ↔ SEL1L` (Cryo-EM PDB `8KES` ERAD translocon: single-chain `+1.00` & `+1.13` → Joint `+2.72`, **40-fold synergy `+1.60`**, beyond-monomer `+1.23`).
  - **Standing Height:** `PTH ↔ PTH1R` (Cryo-EM `7VVL`: `+0.44/+1.57` → `+2.07`, synergy `+0.51`), `IGF1 ↔ IGF1R` (`+0.19/+1.23` → `+1.79`, synergy `+0.55`), `IGFBP5 ↔ PAPPA` (`+1.77`, synergy `+0.77`), `PTPN11 ↔ PDCD1` (`+2.11`), and novel AlphaFold-Multimer `IFNA21 ↔ IFNAR2` (`+2.21`, beyond-monomer `+1.42`, opposing polarity).
  - **Epilepsy (Epi25):** Novel AlphaFold-Multimer `RFC4 ↔ RFC1` (`+0.78/+1.24` → `+2.16`, synergy `+0.92`), `RAF1 ↔ MAP2K1` (synergy `+1.43`), novel AlphaFold-Multimer `DLG1 ↔ MPP2` (`+1.70`, beyond-monomer `+1.70`), and rescued Mendelian `DHDDS ↔ NUS1` (PDB `7PAX`).
  - **Bipolar Disorder (BipEx v2):** `CNOT1 ↔ CNOT9` (PDB `4CRU`, `+1.81`, beyond-monomer `+1.27`, 22 contact bridges) and `MPDZ` homomer (PDB `2IWP`, beyond-monomer `+1.97`).
- **Interface Biophysics:** **83.4%** of interface-driving alleles across 56 spotlight complexes preserve the monomeric fold ($\Delta\Delta G < 1.5\text{ kcal/mol}$), pointing directly toward PPI inhibitors/molecular glues, oligomer stabilizers, nucleic-acid modulators, and inter-domain clamps.

## Paper2Agent MCP Server (Zero Dependencies)

Query all 56 multi-chain 3D assemblies, coupled cross-gene PPI complexes, PAE calibration statistics, and closed-form PAE/Schur-complement calculators directly from Claude Code, Cursor, Gemini CLI, Windsurf, or Antigravity:

```bash
python3 paper2agent/src/multimer_interface_mcp.py --self-test
python3 paper2agent/src/multimer_interface_mcp.py
```

Exposes **7 verified MCP tools**, **4 resources**, and **3 guided prompts**.

## Repository Structure

```text
src/            # Quaternary atlas loader, q-sBBMR/q-sBGMR-RE & ppi-sBBMR/ppi-sBGMR-RE engines
scripts/        # End-to-end data ingestion, 4-cohort + 8-null pipeline, 3D export, figures, video, MCP test
manuscript/     # Two-column Research Article LaTeX source, vector PDF figures, compiled PDF
paper2agent/    # Zero-dependency JSON-RPC 2.0 MCP server, metadata.json & llms.txt
web/            # React + TypeScript + Tailwind + KaTeX + interactive multi-chain 3D viewer source
docs/           # Built static GitHub Pages bundle (interactive site, 56 3D complexes, 1080p video, PDF)
```
