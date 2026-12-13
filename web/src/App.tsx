import React, { useEffect, useMemo, useState } from 'react'
import {
  Atom,
  Check,
  Copy,
  Download,
  ExternalLink,
  FileText,
  Filter,
  GitBranch,
  Layers,
  PlayCircle,
  Search,
  ShieldCheck,
  Sparkles,
  Terminal,
  X,
} from 'lucide-react'
import { MathTex } from './components/MathTex'
import {
  MultimerComplex3DData,
  MultimerComplex3DViewer,
  directionColorHex,
  directionLabel,
  formatVariantClinical,
  resolveVariantDirection,
} from './components/MultimerComplex3DViewer'

interface ChapterItem {
  index: number
  title: string
  start_sec: number
  start_mmss: string
  duration_sec: number
}

interface StructureIndexItem {
  id: string
  file: string
  kind: string
  trait: string
  group: string
  gene1: string
  gene2: string
  pdb_id: string
  has_multichain_3d: boolean
  has_pae_heatmap: boolean
  is_interchain_ppi?: boolean
  dominant_channel?: string
  best_quat_ch?: string
  best_multimer_bf?: number | null
  log10_BF_flat?: number | null
  log10_BF_mono_unified?: number | null
  n_bridges: number
  n_iface_vars: number
  n_active_vars?: number
  log10_BF_beyond_mono: number | null
  log10_BF_main: number | null
  delta_synergy: number | null
}

type ScopeFilter = 'all' | 'interchain' | 'pae'

const CHANNEL_BADGE: Record<string, { label: string; cls: string }> = {
  Q1_Hetero_PPI: { label: 'Q1 Hetero PPI', cls: 'bg-fuchsia-500/15 text-fuchsia-200 border-fuchsia-400/40' },
  Q2_Homomer_Assembly: { label: 'Q2 Homomer', cls: 'bg-amber-500/15 text-amber-200 border-amber-400/40' },
  Q3_DNA_RNA: { label: 'Q3 Interface', cls: 'bg-emerald-500/15 text-emerald-200 border-emerald-400/40' },
  Q4_PAE_Domain: { label: 'Q4 PAE Domain', cls: 'bg-cyan-500/15 text-cyan-200 border-cyan-400/40' },
}

const TRAIT_META: Record<string, { label: string; color: string; pill: string }> = {
  height: { label: 'Standing Height', color: '#2dd4bf', pill: 'bg-teal-500/15 text-teal-300 border-teal-400/35' },
  epilepsy: { label: 'Epilepsy (Epi25)', color: '#c084fc', pill: 'bg-purple-500/15 text-purple-300 border-purple-400/35' },
  ibd: { label: 'IBD / CD / UC', color: '#fb7185', pill: 'bg-rose-500/15 text-rose-300 border-rose-400/35' },
  bipolar: { label: 'Bipolar (BipEx v2)', color: '#facc15', pill: 'bg-amber-500/15 text-amber-300 border-amber-400/35' },
}

const KIND_LABELS: Record<string, string> = {
  coupled_ppi: 'Coupled A↔B PPI',
  hetero_ppi: 'Heteromeric PPI',
  homomer: 'Homomer Assembly',
  dna_rna: 'Protein–DNA/RNA',
  pae_domain: 'PAE Rigid Domain',
}

const FIGURES = [
  {
    id: 'fig1',
    file: './figures/fig1_quaternary_atlas_and_pae_physics.png',
    title: 'Figure 1 · Proteome-Wide Biological Assembly Atlas & Real AlphaFold v6 PAE Calibration',
    caption: 'Experimental PDBe-KB + BioLiP2 macromolecular interface coverage (8,072 proteins, 9,793 bidirectional PPI pairs including 1,500 novel AlphaFold-Multimer complexes), DPAM rigid-domain multiplicity, and empirical PAE separation across 837+ real full L×L AlphaFold v6 PAE matrices.',
  },
  {
    id: 'fig2',
    file: './figures/fig2_eight_null_calibration_and_3way_power.png',
    title: 'Figure 2 · Multimer-Only Permutation Calibration & Solo-Gene Exclusion Benchmark (log₁₀ BF > 3)',
    caption: 'Strict empirical null calibration across 71,268 permuted gene-trait pairs yielding 1 / 71,268 (0.0014%) multimer-only false positives (0/19,009 Height, 0/18,035 Bipolar, 0/17,191 Epilepsy, 1/17,033 IBD) alongside 0/65,303 beyond-monomer and 0/30,397 coupled PPI FPs at log₁₀ BF > 3.',
  },
  {
    id: 'fig3',
    file: './figures/fig3_beyond_monomer_ppi_and_homomer_atlas.png',
    title: 'Figure 3 · Eight Strictly Multimer/PPI-Only Discoveries Missed by Solo-Gene Meta-Regression',
    caption: 'Contrast of Solo-Gene Flat (≤ 3) and Monomer 3D (≤ 3) against Multimer BF (> 3) isolating 5 inter-chain PPI/Homomer/Interface rescues (DOT1L↔Histone H4, CDAN1 Homomer, TFDP2↔E2F2, DHDDS↔NUS1, FURIN) and 3 PAE rigid-domain rescues (GLIS2, PTCH1, NELFA).',
  },
  {
    id: 'fig4',
    file: './figures/fig4_coupled_cross_gene_ppi_discoveries.png',
    title: 'Figure 4 · Cross-Gene Two-Protein PPI Scan (0 / 60,012 > 3) & Multimer-Only Rescues',
    caption: 'Interactome-wide cross-gene coupled interface scan across 60,012 pairs (0/30,397 permutation FP at > 3; 0 real coupled complexes crossing strict log₁₀ BF > 3.0, maximum observed 2.72) paired with the 8 single-gene multimer-only rescues.',
  },
  {
    id: 'fig5',
    file: './figures/fig5_multichain_3d_complex_spotlights.png',
    title: 'Figure 5 · Multi-Chain 3D Biological Assemblies Missed by Solo-Gene Meta-Regression (> 3)',
    caption: 'Real multi-chain 3D experimental PDB and AlphaFold-Multimer complexes for DOT1L↔Histone H4 (6NJ9), CDAN1 Homomer (9CVC), TFDP2↔E2F2 (Q14209-Q14188), and DHDDS↔NUS1 (7PAX) plus PAE rigid-domain spotlights with exact observed/posterior ORs and AFv6 PAE heatmaps.',
  },
  {
    id: 'fig6',
    file: './figures/fig6_pae_linker_pruning_and_dna_homomer_architecture.png',
    title: 'Figure 6 · PAE-Weighted Linker Pruning & Multimer-Only Domain/Interface Architecture (> 3)',
    caption: 'Structural decomposition across the 8 strictly multimer-only discoveries showing how D_PAE = √(d² + PAE²) unlocks GLIS2, PTCH1, and NELFA while heteromeric/homomeric interfaces unlock DOT1L, CDAN1, TFDP2, DHDDS, and FURIN.',
  },
]

const RAW_MCP_URL = 'https://raw.githubusercontent.com/marivascruz/multimer-interface-metaregression/main/paper2agent/src/multimer_interface_mcp.py'

function fmtMultimerBf(v: number): string {
  return v > 3.0 && v < 3.01 ? `+${v.toFixed(3)}` : `+${v.toFixed(2)}`
}

export default function App() {
  const [portal, setPortal] = useState<any>(null)
  const [chapters, setChapters] = useState<ChapterItem[]>([])
  const [selectedSpotId, setSelectedSpotId] = useState<string>('')
  const [spot3d, setSpot3d] = useState<MultimerComplex3DData | null>(null)
  const [loading3d, setLoading3d] = useState<boolean>(false)
  const [ifaceOnlyTable, setIfaceOnlyTable] = useState<boolean>(false)
  const [hoveredVarKey, setHoveredVarKey] = useState<string | null>(null)

  // Filters
  const [spotScope, setSpotScope] = useState<ScopeFilter>('all')
  const [spotTrait, setSpotTrait] = useState<string>('all')
  const [ppiTrait, setPpiTrait] = useState<string>('all')
  const [ppiQuery, setPpiQuery] = useState<string>('')
  const [ppiBothOnly, setPpiBothOnly] = useState<boolean>(false)
  const [catScope, setCatScope] = useState<ScopeFilter>('all')
  const [catTrait, setCatTrait] = useState<string>('all')
  const [catQuery, setCatQuery] = useState<string>('')

  const [lightboxFig, setLightboxFig] = useState<typeof FIGURES[0] | null>(null)
  const [copiedKey, setCopiedKey] = useState<string>('')
  const videoRef = React.useRef<HTMLVideoElement | null>(null)

  useEffect(() => {
    fetch('./data/multimer_portal_data.json')
      .then((r) => r.json())
      .then((d) => {
        setPortal(d)
        if (d.structures_index && d.structures_index.length > 0) {
          const defaultSpot =
            d.structures_index.find((x: StructureIndexItem) => x.id === 'height_hetero_ppi_DOT1L') ||
            d.structures_index.find((x: StructureIndexItem) => x.has_multichain_3d) ||
            d.structures_index[0]
          setSelectedSpotId(defaultSpot.id)
        }
      })
      .catch(console.error)

    fetch('./data/video_chapters.json')
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (d && Array.isArray(d.chapters)) setChapters(d.chapters)
      })
      .catch(() => {})
  }, [])

  useEffect(() => {
    if (!portal || !selectedSpotId) return
    const entry = (portal.structures_index || []).find((x: StructureIndexItem) => x.id === selectedSpotId)
    if (!entry) return
    setLoading3d(true)
    fetch(`./${entry.file}`)
      .then((r) => r.json())
      .then((d) => { setSpot3d(d); setLoading3d(false) })
      .catch(() => setLoading3d(false))
  }, [portal, selectedSpotId])

  const filteredSpots: StructureIndexItem[] = useMemo(() => {
    if (!portal) return []
    return (portal.structures_index || []).filter((s: StructureIndexItem) => {
      const isInterchain = s.is_interchain_ppi ?? (s.kind !== 'pae_domain')
      if (spotScope === 'interchain' && !isInterchain) return false
      if (spotScope === 'pae' && isInterchain) return false
      if (spotTrait !== 'all' && s.trait !== spotTrait) return false
      return true
    })
  }, [portal, spotScope, spotTrait])

  useEffect(() => {
    if (filteredSpots.length > 0 && !filteredSpots.some((s) => s.id === selectedSpotId)) {
      setSelectedSpotId(filteredSpots[0].id)
    }
  }, [filteredSpots, selectedSpotId])

  const filteredPpis = useMemo(() => {
    if (!portal) return []
    const rows: any[] = []
    for (const [tk, list] of Object.entries<any[]>(portal.ppi_complex_catalogs || {})) {
      if (ppiTrait !== 'all' && tk !== ppiTrait) continue
      for (const r of list) {
        if (ppiBothOnly && !(r.both_chains_concordant || r.both_chains_active)) continue
        const q = ppiQuery.trim().toLowerCase()
        if (q && !`${r.gene1} ${r.gene2} ${r.pdbs || ''} ${r.source || ''}`.toLowerCase().includes(q)) continue
        rows.push({ ...r, trait: tk })
      }
    }
    rows.sort((a, b) => (Number(b.log10_BF_ppi_beyond_mono || -99) + Number(b.delta_synergy_log10BF || 0)) - (Number(a.log10_BF_ppi_beyond_mono || -99) + Number(a.delta_synergy_log10BF || 0)))
    return rows.slice(0, 80)
  }, [portal, ppiTrait, ppiQuery, ppiBothOnly])

  const filteredCatalog = useMemo(() => {
    if (!portal) return []
    const rows: any[] = []
    for (const [tk, list] of Object.entries<any[]>(portal.catalogs || {})) {
      if (catTrait !== 'all' && tk !== catTrait) continue
      for (const r of list) {
        const bestM = Number(r.best_multimer_bf ?? 0)
        const flat = Number(r.log10_BF_flat ?? 0)
        const mono = Number(r.log10_BF_mono_unified ?? 0)
        if (!(bestM > 3.0 && flat <= 3.0 && mono <= 3.0)) continue
        const isInterchain = r.is_interchain_ppi ?? (r.dominant_channel !== 'Q4_PAE_Domain')
        if (catScope === 'interchain' && !isInterchain) continue
        if (catScope === 'pae' && isInterchain) continue
        const q = catQuery.trim().toLowerCase()
        if (q && !`${r.gene_name} ${r.top_partner_gene || ''} ${r.dominant_channel || ''} ${r.top_iface_pdbs || ''}`.toLowerCase().includes(q)) continue
        rows.push({ ...r, trait: tk, is_interchain_ppi: isInterchain })
      }
    }
    rows.sort((a, b) => {
      const aI = a.is_interchain_ppi ? 0 : 1
      const bI = b.is_interchain_ppi ? 0 : 1
      if (aI !== bI) return aI - bI
      return Number(b.best_multimer_bf || -99) - Number(a.best_multimer_bf || -99)
    })
    return rows.slice(0, 80)
  }, [portal, catScope, catTrait, catQuery])

  const spotByTraitGene = useMemo(() => {
    const map = new Map<string, StructureIndexItem>()
    for (const s of (portal?.structures_index || []) as StructureIndexItem[]) {
      map.set(`${s.trait}:${s.gene1}`, s)
    }
    return map
  }, [portal])

  const jumpTo3D = (trait: string, gene: string) => {
    const s = spotByTraitGene.get(`${trait}:${gene}`)
    if (!s) return
    setSpotScope('all')
    setSpotTrait('all')
    setSelectedSpotId(s.id)
    document.getElementById('viewer3d')?.scrollIntoView({ behavior: 'smooth' })
  }

  const copyText = (key: string, txt: string) => {
    navigator.clipboard.writeText(txt).then(() => {
      setCopiedKey(key)
      setTimeout(() => setCopiedKey(''), 1500)
    })
  }

  const jumpVideo = (sec: number) => {
    if (videoRef.current) {
      videoRef.current.currentTime = sec
      videoRef.current.play().catch(() => {})
    }
  }

  const claudeCmd =
    `mkdir -p ~/.rivas-paper2agent && \\\n` +
    `curl -fsSL ${RAW_MCP_URL} -o ~/.rivas-paper2agent/multimer_interface_mcp.py && \\\n` +
    `claude mcp add multimer-interface-metaregression-paper2agent --scope user -- python3 ~/.rivas-paper2agent/multimer_interface_mcp.py`

  const mcpJson = JSON.stringify({
    mcpServers: {
      'multimer-interface-metaregression-paper2agent': {
        command: 'python3',
        args: ['~/.rivas-paper2agent/multimer_interface_mcp.py'],
      },
    },
  }, null, 2)

  if (!portal) {
    return (
      <div className="min-h-screen bg-[#060913] text-slate-200 flex items-center justify-center font-mono text-sm">
        Loading Quaternary Biological Assembly, PPI/DNA &amp; PAE Atlas...
      </div>
    )
  }

  const atlas = portal.atlas
  const paeCal = portal.pae_calibration
  const aggCal = portal.aggregate_calibration
  const aggPow = portal.aggregate_power

  return (
    <div className="min-h-screen bg-[#060913] text-slate-100">
      {/* Sticky Header */}
      <header className="sticky top-0 z-40 border-b border-slate-800/80 bg-[#060913]/90 backdrop-blur-md">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-fuchsia-500/25 to-cyan-500/25 border border-fuchsia-400/40 flex items-center justify-center font-mono font-extrabold text-xs text-fuchsia-300">
              Q3D
            </div>
            <div>
              <div className="text-sm font-bold text-white leading-tight">Multimer, PPI/DNA &amp; PAE 3D Meta-Regression</div>
              <div className="text-[11px] font-mono text-slate-400">Rivas Lab · Stanford Biomedical Data Science</div>
            </div>
          </div>
          <nav className="hidden lg:flex items-center gap-4 text-xs font-semibold text-slate-300">
            <a href="#video" className="hover:text-cyan-300 transition whitespace-nowrap">3B1B Video</a>
            <a href="#benchmarks" className="hover:text-cyan-300 transition whitespace-nowrap">3-Way &amp; 8 Nulls</a>
            <a href="#viewer3d" className="hover:text-fuchsia-300 transition whitespace-nowrap">3D Assemblies &amp; PAE</a>
            <a href="#coupled-ppi" className="hover:text-emerald-300 transition whitespace-nowrap">Coupled A↔B PPIs</a>
            <a href="#catalog" className="hover:text-cyan-300 transition whitespace-nowrap">Catalog</a>
            <a href="#figures" className="hover:text-cyan-300 transition whitespace-nowrap">Figures</a>
            <a href="#methods" className="hover:text-cyan-300 transition whitespace-nowrap">Methods</a>
            <a href="#paper2agent" className="text-purple-300 hover:text-purple-200 transition whitespace-nowrap">Paper2Agent MCP</a>
          </nav>
          <div className="flex shrink-0 items-center gap-2">
            <a
              href="./paper/multimer_interface_technical_writeup.pdf"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 whitespace-nowrap px-2.5 py-1.5 rounded-lg bg-emerald-500/15 border border-emerald-400/45 text-emerald-200 text-xs font-bold hover:bg-emerald-500/25 hover:text-white transition"
            >
              <FileText className="w-3.5 h-3.5" /> Technical PDF
            </a>
            <a
              href="https://marivascruz.github.io/"
              className="inline-flex items-center gap-1 whitespace-nowrap px-2.5 py-1.5 rounded-lg bg-slate-900 border border-slate-700 text-slate-300 text-xs font-semibold hover:text-white transition"
            >
              Lab Hub ↗
            </a>
          </div>
        </div>
      </header>

      {/* Hero Section */}
      <section className="relative overflow-hidden border-b border-slate-800/80 bg-grid-3b1b py-14 sm:py-16">
        <div className="absolute -top-28 left-1/2 -translate-x-1/2 w-[900px] h-[360px] bg-gradient-to-r from-fuchsia-500/15 via-cyan-500/15 to-emerald-500/10 blur-3xl pointer-events-none" />
        <div className="max-w-7xl mx-auto px-4 sm:px-6 relative">
          <div className="flex flex-wrap items-center gap-2 mb-4">
            <span className="px-3 py-1 rounded-full text-[11px] font-mono font-semibold bg-fuchsia-500/15 border border-fuchsia-400/40 text-fuchsia-200">
              Strict Multimer-Only Filter: Multimer log₁₀ BF &gt; 3 &amp; Solo Flat/Mono 3D ≤ 3
            </span>
            <span className="px-3 py-1 rounded-full text-[11px] font-mono font-semibold bg-cyan-500/15 border border-cyan-400/40 text-cyan-200">
              5 Inter-Chain PPI/Homomer/Interface + 3 PAE Rigid Domains
            </span>
            <span className="px-3 py-1 rounded-full text-[11px] font-mono font-semibold bg-emerald-500/15 border border-emerald-400/40 text-emerald-200">
              1 / 71,268 (0.0014%) Multimer-Only Perm FPR
            </span>
          </div>

          <h1 className="font-serif text-3xl sm:text-5xl font-semibold tracking-tight text-white max-w-5xl leading-[1.1]">
            Multimer &amp; PPI-Only Discoveries{' '}
            <span className="italic text-transparent bg-clip-text bg-gradient-to-r from-cyan-300 via-fuchsia-300 to-emerald-300">
              Missed by Solo-Gene Meta-Regression (log₁₀ BF &gt; 3)
            </span>
          </h1>

          <p className="mt-4 text-slate-300 text-base sm:text-lg max-w-4xl leading-relaxed">
            Focused strictly on the <strong className="text-fuchsia-200">{aggPow.total_unique_multimer_only_gt3 ?? 8} discoveries</strong> that cross{' '}
            <code className="text-cyan-300">log₁₀ BF &gt; 3.0</code> in multimer / PPI / PAE interface meta-regression while remaining{' '}
            <strong className="text-white">undiscovered in solo-gene flat (≤ 3) and monomer 3D (≤ 3) meta-regression</strong>:{' '}
            <strong className="text-fuchsia-200">{aggPow.total_interchain_ppi_only_gt3 ?? 5} inter-chain PPI / homomer / peptide-interface loci</strong>{' '}
            (<code className="text-cyan-300">DOT1L↔Histone H4</code>, <code className="text-amber-300">CDAN1 Homomer</code>, <code className="text-fuchsia-300">TFDP2↔E2F2</code>, <code className="text-purple-300">DHDDS↔NUS1</code>, <code className="text-emerald-300">FURIN</code>) plus{' '}
            <strong className="text-cyan-200">{aggPow.total_pae_domain_only_gt3 ?? 3} PAE rigid-domain / latch rescues</strong>{' '}
            (<code className="text-cyan-300">GLIS2</code>, <code className="text-cyan-300">PTCH1</code>, <code className="text-cyan-300">NELFA</code>).
          </p>

          <div className="mt-7 flex flex-wrap gap-3">
            <a href="#viewer3d" className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-gradient-to-r from-cyan-400 to-fuchsia-400 text-slate-950 font-bold text-sm hover:opacity-95 transition shadow-lg shadow-cyan-500/20">
              <Atom className="w-4 h-4" /> Explore All {portal.n_3d_complex_spotlights} Multimer-Only 3D Assemblies
            </a>
            <a href="#video" className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-slate-900 border border-slate-700 text-white font-bold text-sm hover:border-cyan-400/60 transition">
              <PlayCircle className="w-4 h-4 text-cyan-300" /> Watch 1080p 3B1B Video
            </a>
            <a
              href="./paper/multimer_interface_technical_writeup.pdf"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-emerald-500/15 border border-emerald-400/45 text-emerald-200 font-bold text-sm hover:bg-emerald-500/25 transition"
            >
              <FileText className="w-4 h-4" /> Technical PDF
            </a>
            <a href="#paper2agent" className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-purple-500/15 border border-purple-400/45 text-purple-200 font-bold text-sm hover:bg-purple-500/25 transition">
              <Sparkles className="w-4 h-4" /> Paper2Agent MCP
            </a>
          </div>

          {/* 6 KPI Stat Tiles */}
          <div className="mt-10 grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-3">
            {[
              { val: `${aggPow.total_unique_multimer_only_gt3 ?? 8}`, lbl: 'Multimer-Only (> 3)', sub: `Missed by Solo Flat (${aggPow.total_unique_flat_gt3}) & Mono 3D (${aggPow.total_unique_mono_gt3})`, col: 'text-emerald-300' },
              { val: `${aggPow.total_interchain_ppi_only_gt3 ?? 5} / ${aggPow.total_pae_domain_only_gt3 ?? 3}`, lbl: 'Inter-Chain / PAE Split', sub: '5 PPI·Homomer·Iface + 3 PAE domains', col: 'text-fuchsia-300' },
              { val: `${aggPow.total_coupled_ppi_sig_gt3 ?? 0}`, lbl: 'Coupled A↔B PPI (> 3)', sub: `Max obs ${Number(aggPow.max_observed_ppi_bf ?? portal.max_observed_ppi_bf ?? 2.72).toFixed(2)} (${(aggPow.n_ppi_tested ?? portal.n_ppi_tested ?? 60012).toLocaleString()} tested)`, col: 'text-amber-300' },
              { val: `${aggCal.perm_n_multimer_only_gt3 ?? 1} / ${(aggCal.total_genes_permuted ?? 71268).toLocaleString()}`, lbl: 'Multimer-Only Perm (> 3)', sub: `FPR = ${((aggCal.agg_multimer_only_fpr ?? 1.4e-5) * 100).toFixed(4)}% across 4 cohorts`, col: 'text-sky-300' },
              { val: `${atlas.n_total_bidirectional_ppi_pairs.toLocaleString()}`, lbl: 'Heteromeric PPI Pairs', sub: `${atlas.n_exp_pdb_ppi_pairs.toLocaleString()} PDB + ${atlas.n_afm_novel_ppi_pairs.toLocaleString()} AF-Multimer`, col: 'text-cyan-300' },
              { val: `${paeCal.same_dpam_domain_pae_median_A} vs ${paeCal.diff_dpam_domain_pae_median_A} Å`, lbl: 'Real AFv6 PAE Separation', sub: `${paeCal.n_real_full_pae_proteins_benchmarked} full PAE matrices`, col: 'text-purple-300' },
            ].map((k, idx) => (
              <div key={idx} className="rounded-2xl border border-slate-800 bg-slate-950/80 p-3.5">
                <div className={`font-mono text-lg sm:text-xl font-extrabold ${k.col}`}>{k.val}</div>
                <div className="text-xs font-semibold text-slate-200 mt-0.5">{k.lbl}</div>
                <div className="text-[10.5px] font-mono text-slate-400 mt-1">{k.sub}</div>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* 3Blue1Brown Video Section */}
      <section id="video" className="py-14 border-b border-slate-800/80">
        <div className="max-w-7xl mx-auto px-4 sm:px-6">
          <div className="flex flex-wrap items-end justify-between gap-4 mb-6">
            <div>
              <div className="text-xs font-mono font-bold uppercase tracking-wider text-cyan-400">Animated Visual Explainer · 1080p HD</div>
              <h2 className="font-serif text-2xl sm:text-3xl font-semibold text-white mt-1">
                3Blue1Brown-Style Walkthrough: Assemblies, PPI/DNA Interfaces &amp; PAE Distances
              </h2>
            </div>
            <a
              href="./video/multimer_interface_3b1b_explainer.mp4"
              download
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-900 border border-slate-700 text-xs font-mono text-slate-300 hover:text-white"
            >
              <Download className="w-3.5 h-3.5" /> Download 1080p MP4
            </a>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
            <div className="lg:col-span-8 rounded-2xl overflow-hidden border border-slate-800 bg-black shadow-2xl">
              <video
                ref={videoRef}
                controls
                preload="metadata"
                className="w-full aspect-video bg-black"
                src="./video/multimer_interface_3b1b_explainer.mp4"
              />
            </div>
            <div className="lg:col-span-4 rounded-2xl border border-slate-800 bg-slate-950/70 p-4">
              <div className="text-xs font-mono font-bold uppercase tracking-wider text-slate-400 mb-3">
                Video Chapters ({chapters.length || 7})
              </div>
              <div className="space-y-1.5">
                {chapters.map((c) => (
                  <button
                    key={c.index}
                    type="button"
                    onClick={() => jumpVideo(c.start_sec)}
                    className="w-full text-left flex items-center justify-between gap-3 px-3 py-2 rounded-xl bg-slate-900/80 border border-slate-800 hover:border-cyan-400/50 hover:bg-slate-900 transition"
                  >
                    <div className="flex items-center gap-2.5 min-w-0">
                      <span className="font-mono text-[11px] font-bold text-cyan-300 shrink-0">0{c.index}</span>
                      <span className="text-xs font-medium text-slate-200 truncate">{c.title}</span>
                    </div>
                    <span className="font-mono text-[11px] text-slate-400 shrink-0">{c.start_mmss}</span>
                  </button>
                ))}
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Multimer-Only Cohort Audit & Permutation Nulls */}
      <section id="benchmarks" className="py-14 border-b border-slate-800/80 bg-slate-950/40">
        <div className="max-w-7xl mx-auto px-4 sm:px-6">
          <div className="text-xs font-mono font-bold uppercase tracking-wider text-emerald-400">
            Strict Solo-Gene Exclusion &amp; Permutation Null Calibration (log₁₀ BF &gt; 3)
          </div>
          <h2 className="font-serif text-2xl sm:text-3xl font-semibold text-white mt-1">
            Cohort Breakdown: Solo-Gene Excluded (&gt;3) vs. Strictly Multimer-Only Discoveries
          </h2>
          <p className="text-sm text-slate-400 mt-1 max-w-3xl">
            Every locus shown on this page passes <code className="text-cyan-300">best_multimer_bf &gt; 3.0</code> while remaining{' '}
            <code className="text-slate-200">log₁₀ BF_flat ≤ 3.0</code> AND <code className="text-slate-200">log₁₀ BF_mono_unified ≤ 3.0</code>.
            All solo-gene discoveries already detected by flat or monomer 3D meta-regression are excluded.
          </p>

          <div className="mt-6 grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
            {(['height', 'ibd', 'epilepsy', 'bipolar'] as const).map((tk) => {
              const c = portal.cohorts[tk]
              const tm = TRAIT_META[tk]
              if (!c) return null
              const b = c.benchmark
              const pn = c.perm_null
              const pp = c.ppi_perm_null
              const nMultOnly = b.n_unique_multimer_only_gt3 ?? 0
              const nInter = b.n_interchain_ppi_only_gt3 ?? 0
              const nPae = b.n_pae_domain_only_gt3 ?? 0
              const permMultFp = pn.perm_n_multimer_only_gt3 ?? 0
              const permTot = pn.n_genes_total_permuted ?? pn.n_genes_permuted
              const permMultFpr = pn.perm_fpr_multimer_only_gt3 ?? 0
              return (
                <div key={tk} className="rounded-2xl border border-slate-800 bg-[#080d1a] p-4 flex flex-col justify-between">
                  <div>
                    <div className="flex items-center justify-between gap-2">
                      <span className={`px-2.5 py-0.5 rounded-full text-[11px] font-mono font-bold border ${tm.pill}`}>{tm.label}</span>
                      <span className="text-[11px] font-mono text-slate-400">{b.n_unique_genes_tested.toLocaleString()} genes</span>
                    </div>
                    <div className="mt-4 grid grid-cols-3 gap-2 text-center">
                      <div className="rounded-xl bg-slate-900/90 border border-slate-800 p-2">
                        <div className="font-mono text-base font-bold text-slate-400">{b.n_unique_flat_gt3 ?? 0}</div>
                        <div className="text-[10px] text-slate-500">Solo Flat (Excl.)</div>
                      </div>
                      <div className="rounded-xl bg-slate-900/90 border border-slate-800 p-2">
                        <div className="font-mono text-base font-bold text-slate-400">{b.n_unique_mono_gt3 ?? 0}</div>
                        <div className="text-[10px] text-slate-500">Solo Mono (Excl.)</div>
                      </div>
                      <div className="rounded-xl bg-fuchsia-500/15 border border-fuchsia-400/50 p-2">
                        <div className="font-mono text-base font-extrabold text-fuchsia-200">{nMultOnly}</div>
                        <div className="text-[10px] text-fuchsia-300">Multimer-Only</div>
                      </div>
                    </div>
                    <div className="mt-3 space-y-1 text-xs font-mono">
                      <div className="flex justify-between">
                        <span className="text-slate-400">Inter-Chain / PAE:</span>
                        <span className="text-emerald-300 font-bold">{nInter} Q1–Q3 / {nPae} Q4</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-400">Coupled A↔B PPI (&gt;3):</span>
                        <span className="text-amber-300 font-bold">
                          {c.n_ppi_sig_gt3 ?? 0}
                          {c.max_observed_ppi_bf != null ? ` (max ${Number(c.max_observed_ppi_bf).toFixed(2)})` : ''}
                        </span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-400">Multimer-Only Perm (&gt;3):</span>
                        <span className="text-cyan-300">
                          {permMultFp}/{permTot.toLocaleString()} ({permMultFpr.toFixed(5)})
                        </span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-400">PPI Perm Null (&gt;3):</span>
                        <span className="text-purple-300">
                          {pp.perm_n_ppi_gt3 ?? 0}/{pp.n_ppi_complexes_permuted.toLocaleString()} ({(pp.perm_fpr_ppi_gt3 ?? 0).toFixed(5)})
                        </span>
                      </div>
                    </div>
                  </div>
                  <div className="mt-3 pt-2.5 border-t border-slate-800/80 text-[10.5px] font-mono text-slate-400">
                    {b.multimer_only_genes && b.multimer_only_genes.length > 0 ? (
                      <>
                        <span className="text-fuchsia-300">Multimer-Only: </span>
                        {b.multimer_only_genes.join(', ')}
                      </>
                    ) : (
                      <span className="text-slate-500">0 multimer-only discoveries at &gt; 3.0</span>
                    )}
                  </div>
                </div>
              )
            })}
          </div>
        </div>
      </section>

      {/* Multi-Chain 3D Biological Assemblies & Real PAE Matrix Viewer */}
      <section id="viewer3d" className="py-14 border-b border-slate-800/80">
        <div className="max-w-7xl mx-auto px-4 sm:px-6">
          <div className="flex flex-wrap items-end justify-between gap-4 mb-5">
            <div>
              <div className="text-xs font-mono font-bold uppercase tracking-wider text-fuchsia-400">
                Interactive Multimer-Only 3D Explorer · {portal.n_3d_complex_spotlights} Discoveries ({portal.n_3d_multichain_resolved} Multi-Chain 3D + {portal.n_3d_with_real_pae_heatmap} Real AFv6 PAE Heatmaps)
              </div>
              <h2 className="font-serif text-2xl sm:text-3xl font-semibold text-white mt-1">
                Rotate Multimer Assemblies Missed by Solo-Gene Meta-Regression
              </h2>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <div className="inline-flex rounded-xl border border-slate-800 bg-slate-950 p-0.5 text-xs font-mono">
                {([
                  ['all', `All ${portal.n_3d_complex_spotlights} Multimer-Only (>3)`],
                  ['interchain', `Inter-Chain PPI/Homomer (${portal.n_3d_interchain_ppi_spotlights ?? 5})`],
                  ['pae', `PAE Domains (${portal.n_3d_pae_domain_spotlights ?? 3})`],
                ] as [ScopeFilter, string][]).map(([val, lbl]) => (
                  <button
                    key={val}
                    type="button"
                    onClick={() => setSpotScope(val)}
                    className={`px-2.5 py-1 rounded-lg font-semibold transition ${
                      spotScope === val
                        ? 'bg-fuchsia-500/20 text-fuchsia-200 border border-fuchsia-400/40'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    {lbl}
                  </button>
                ))}
              </div>
              <select
                value={spotTrait}
                onChange={(e) => setSpotTrait(e.target.value)}
                className="rounded-lg bg-slate-900 border border-slate-700 px-3 py-1.5 text-xs font-mono text-slate-200"
              >
                <option value="all">All Traits</option>
                <option value="height">Standing Height (5)</option>
                <option value="ibd">IBD / CD (2)</option>
                <option value="epilepsy">Epilepsy (1)</option>
              </select>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
            {/* Left Complex Selector Rail */}
            <div className="lg:col-span-4 rounded-2xl border border-slate-800 bg-slate-950/70 p-3 max-h-[640px] overflow-y-auto space-y-2">
              {filteredSpots.map((s) => {
                const active = s.id === selectedSpotId
                const tm = TRAIT_META[s.trait] || TRAIT_META.height
                const chMeta = CHANNEL_BADGE[s.dominant_channel || ''] || {
                  label: KIND_LABELS[s.kind] || s.kind,
                  cls: 'bg-slate-800 text-slate-300 border-slate-700',
                }
                const bestBf = s.best_multimer_bf ?? s.log10_BF_main
                return (
                  <button
                    key={s.id}
                    type="button"
                    onClick={() => setSelectedSpotId(s.id)}
                    className={`w-full text-left rounded-xl p-3 border transition ${
                      active
                        ? 'bg-cyan-500/15 border-cyan-400/60 shadow-lg shadow-cyan-500/10'
                        : 'bg-slate-900/70 border-slate-800 hover:border-slate-600'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono text-sm font-bold text-white">
                        {s.is_interchain_ppi ? `${s.gene1} ↔ ${s.gene2}` : `${s.gene1} · ${s.gene2}`}
                      </span>
                      <span className={`px-2 py-0.5 rounded-full text-[10px] font-mono border shrink-0 ${tm.pill}`}>{s.group}</span>
                    </div>
                    <div className="mt-1.5 flex flex-wrap items-center gap-1.5 text-[10px] font-mono text-slate-400">
                      <span className={`px-1.5 py-0.5 rounded border font-bold ${chMeta.cls}`}>{chMeta.label}</span>
                      <span>{s.pdb_id}</span>
                      {s.has_multichain_3d && <span className="text-emerald-300">· {s.n_bridges} bridges</span>}
                    </div>
                    <div className="mt-2 grid grid-cols-3 gap-1.5 text-[10.5px] font-mono pt-1.5 border-t border-slate-800/80">
                      <div>
                        <span className="text-slate-500 block text-[9px]">Solo Flat</span>
                        <span className="text-slate-300">{s.log10_BF_flat != null ? s.log10_BF_flat.toFixed(2) : '—'}</span>
                      </div>
                      <div>
                        <span className="text-slate-500 block text-[9px]">Solo Mono 3D</span>
                        <span className="text-sky-300">{s.log10_BF_mono_unified != null ? s.log10_BF_mono_unified.toFixed(2) : '—'}</span>
                      </div>
                      <div className="text-right">
                        <span className="text-fuchsia-300 block text-[9px]">Multimer (&gt;3)</span>
                        <span className="text-emerald-300 font-extrabold">
                          {bestBf != null ? fmtMultimerBf(bestBf) : '—'}
                        </span>
                      </div>
                    </div>
                  </button>
                )
              })}
            </div>

            {/* Right Live 3D Assembly & Variant Evidence Panel */}
            <div className="lg:col-span-8 space-y-4">
              {loading3d || !spot3d ? (
                <div className="h-[460px] rounded-2xl border border-slate-800 bg-slate-950 flex items-center justify-center font-mono text-sm text-slate-400">
                  Loading 3D Biological Assembly &amp; PAE Matrix...
                </div>
              ) : (
                <>
                  <MultimerComplex3DViewer data={spot3d} highlightedKey={hoveredVarKey} />

                  {/* Metrics + Top Driving Complex & Interface Mutations Table */}
                  <div className="rounded-2xl border border-slate-800 bg-[#080d1a] p-4">
                    <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-slate-800">
                      <div>
                        <h3 className="font-mono text-base font-bold text-white">
                          {spot3d.metrics.is_interchain_ppi ? `${spot3d.gene1} ↔ ${spot3d.chain_b_label}` : `${spot3d.gene1} — ${spot3d.chain_b_label}`}
                        </h3>
                        <div className="text-xs font-mono text-slate-400">
                          {TRAIT_META[spot3d.trait]?.label} ({spot3d.group}) · Structure: {spot3d.pdb_id} ({spot3d.pdb_source})
                          {spot3d.pDockQ != null ? ` · pDockQ=${spot3d.pDockQ.toFixed(2)}` : ''}
                        </div>
                      </div>
                      <div className="flex flex-wrap items-center gap-2 text-xs font-mono">
                        {spot3d.metrics.log10_BF_flat != null && (
                          <span className="px-2 py-1 rounded-lg bg-slate-900 border border-slate-700 text-slate-300">
                            Solo Flat: {spot3d.metrics.log10_BF_flat.toFixed(2)}
                          </span>
                        )}
                        {spot3d.metrics.log10_BF_mono_unified != null && (
                          <span className="px-2 py-1 rounded-lg bg-sky-500/10 border border-sky-500/35 text-sky-300">
                            Solo Mono 3D: {spot3d.metrics.log10_BF_mono_unified.toFixed(2)}
                          </span>
                        )}
                        <span className="px-2.5 py-1 rounded-lg bg-emerald-500/15 border border-emerald-400/50 text-emerald-200 font-extrabold">
                          Multimer BF (&gt;3): {fmtMultimerBf(spot3d.metrics.best_multimer_bf ?? spot3d.metrics.log10_BF_quat_unified ?? 0)}
                        </span>
                      </div>
                    </div>

                    <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
                      <div className="text-[11px] font-mono text-slate-400">
                        Top rare coding variants (exact observed OR when both counts ≥ 1 · Bayesian posterior direction)
                      </div>
                      <div className="inline-flex rounded-lg border border-slate-800 bg-slate-950 p-0.5 text-[11px] font-mono">
                        <button
                          type="button"
                          onClick={() => setIfaceOnlyTable(false)}
                          className={`px-2.5 py-0.5 rounded-md font-semibold transition ${
                            !ifaceOnlyTable ? 'bg-cyan-500/20 text-cyan-200' : 'text-slate-400 hover:text-slate-200'
                          }`}
                        >
                          All Top Variants
                        </button>
                        <button
                          type="button"
                          onClick={() => setIfaceOnlyTable(true)}
                          className={`px-2.5 py-0.5 rounded-md font-semibold transition ${
                            ifaceOnlyTable ? 'bg-emerald-500/20 text-emerald-200' : 'text-slate-400 hover:text-slate-200'
                          }`}
                        >
                          Interface Only
                        </button>
                      </div>
                    </div>

                    <div className="mt-2.5 overflow-x-auto">
                      <table className="w-full text-left text-xs font-mono">
                        <thead className="text-[11px] text-slate-400 border-b border-slate-800">
                          <tr>
                            <th className="py-1.5 pr-3">Chain</th>
                            <th className="py-1.5 pr-3">Mutation</th>
                            <th className="py-1.5 pr-3">Site</th>
                            <th className="py-1.5 pr-3">
                              {spot3d.is_quant
                                ? 'Height Effect (cm / SD)'
                                : 'Odds Ratio · Case AF vs Ctrl AF (Cases:Ctrls)'}
                            </th>
                            <th className="py-1.5 pr-3">Direction</th>
                            <th className="py-1.5 pr-3">AM</th>
                            <th className="py-1.5 pr-3">RaSP ΔΔG</th>
                            <th className="py-1.5">ESM-1b</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-800/60">
                          {spot3d.variants
                            .filter((v) => (!ifaceOnlyTable ? true : v.in_interface))
                            .sort((a, b) => {
                              const aN = resolveVariantDirection(a, spot3d.is_quant) === 'neutral' ? 1 : 0
                              const bN = resolveVariantDirection(b, spot3d.is_quant) === 'neutral' ? 1 : 0
                              if (aN !== bN) return aN - bN
                              return b.magnitude - a.magnitude
                            })
                            .slice(0, 10)
                            .map((v, i) => {
                              const dir = resolveVariantDirection(v, spot3d.is_quant)
                              const dCol = directionColorHex(dir)
                              const clin = formatVariantClinical(v, spot3d.is_quant)
                              const vKey = `${v.chain}-${v.aa_change}`
                              return (
                                <tr
                                  key={`${vKey}-${i}`}
                                  onMouseEnter={() => setHoveredVarKey(vKey)}
                                  onMouseLeave={() => setHoveredVarKey((prev) => (prev === vKey ? null : prev))}
                                  className="hover:bg-slate-900/70 cursor-pointer"
                                >
                                  <td className="py-1.5 pr-3">
                                    <span className={v.chain === 'B' ? 'text-fuchsia-300 font-bold' : 'text-cyan-300 font-bold'}>
                                      {v.chain === 'A' ? spot3d.gene1 : spot3d.gene2}
                                    </span>
                                  </td>
                                  <td className="py-1.5 pr-3 text-white font-semibold">{v.aa_change}</td>
                                  <td className="py-1.5 pr-3 whitespace-nowrap">
                                    <span className={v.in_interface ? 'text-emerald-300' : 'text-slate-400'}>
                                      {v.in_interface ? '● Iface' : 'Domain'}
                                    </span>
                                    {v.dist_partner_A != null && (
                                      <span className="ml-1 text-[10px] text-slate-500">
                                        {v.dist_partner_A.toFixed(1)}Å
                                      </span>
                                    )}
                                  </td>
                                  <td className="py-1.5 pr-3 text-slate-100 whitespace-nowrap">
                                    <span className="font-bold">{clin.primary}</span>
                                    {clin.detail && (
                                      <span className="ml-1.5 text-[10.5px] text-slate-400">
                                        · {clin.detail}
                                      </span>
                                    )}
                                  </td>
                                  <td className="py-1.5 pr-3 whitespace-nowrap">
                                    <span
                                      className="rounded px-1.5 py-0.5 text-[10.5px] font-bold"
                                      style={{ color: dCol, backgroundColor: `${dCol}22` }}
                                    >
                                      {directionLabel(dir)}
                                    </span>
                                  </td>
                                  <td className="py-1.5 pr-3 text-slate-300">{v.am != null ? v.am.toFixed(2) : '—'}</td>
                                  <td className={`py-1.5 pr-3 ${v.ddg != null && v.ddg >= 2.0 ? 'text-orange-300' : 'text-purple-300'}`}>
                                    {v.ddg != null ? `${v.ddg >= 0 ? '+' : ''}${v.ddg.toFixed(1)}` : '—'}
                                  </td>
                                  <td className="py-1.5 text-slate-300">{v.esm1b != null ? v.esm1b.toFixed(1) : '—'}</td>
                                </tr>
                              )
                            })}
                        </tbody>
                      </table>
                    </div>
                  </div>
                </>
              )}
            </div>
          </div>
        </div>
      </section>

      {/* Coupled Cross-Gene Two-Protein PPI Explorer */}
      <section id="coupled-ppi" className="py-14 border-b border-slate-800/80 bg-slate-950/40">
        <div className="max-w-7xl mx-auto px-4 sm:px-6">
          <div className="flex flex-wrap items-end justify-between gap-4 mb-5">
            <div>
              <div className="text-xs font-mono font-bold uppercase tracking-wider text-fuchsia-400">
                Cross-Gene Coupled Interface Meta-Regression (ppi-sBBMR &amp; ppi-sBGMR-RE · Strict log₁₀ BF &gt; 3)
              </div>
              <h2 className="font-serif text-2xl sm:text-3xl font-semibold text-white mt-1">
                Facing-Surface Human Protein–Protein Interaction Complexes (log₁₀ BF &gt; 3)
              </h2>
            </div>
            {filteredPpis.length > 0 && (
              <div className="flex flex-wrap items-center gap-2">
                <div className="relative">
                  <Search className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-2.5" />
                  <input
                    value={ppiQuery}
                    onChange={(e) => setPpiQuery(e.target.value)}
                    placeholder="Filter gene / PDB..."
                    className="pl-8 pr-3 py-1.5 rounded-lg bg-slate-900 border border-slate-700 text-xs font-mono text-slate-200 w-44"
                  />
                </div>
                <select value={ppiTrait} onChange={(e) => setPpiTrait(e.target.value)} className="rounded-lg bg-slate-900 border border-slate-700 px-3 py-1.5 text-xs font-mono text-slate-200">
                  <option value="all">All Traits</option>
                  <option value="height">Standing Height</option>
                  <option value="epilepsy">Epilepsy</option>
                  <option value="ibd">IBD / CD / UC</option>
                  <option value="bipolar">Bipolar</option>
                </select>
                <label className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-slate-900 border border-slate-700 text-xs font-mono text-slate-300 cursor-pointer">
                  <input type="checkbox" checked={ppiBothOnly} onChange={(e) => setPpiBothOnly(e.target.checked)} className="accent-fuchsia-400" />
                  Both Chains Active
                </label>
              </div>
            )}
          </div>

          {filteredPpis.length === 0 ? (
            <div className="rounded-2xl border border-slate-800 bg-[#080d1a] p-6">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <div className="inline-flex items-center gap-2 rounded-full border border-amber-400/40 bg-amber-500/10 px-3 py-1 font-mono text-[11px] font-bold text-amber-200">
                    0 Coupled Cross-Gene A↔B Complexes Pass log₁₀ BF &gt; 3.0
                  </div>
                  <p className="mt-3 text-sm text-slate-300 max-w-3xl leading-relaxed">
                    Across <strong className="text-white">{(portal.n_ppi_tested ?? aggPow.n_ppi_tested ?? 60012).toLocaleString()}</strong> coupled
                    cross-gene heteromeric PPI interface tests spanning Standing Height, Epilepsy, IBD, and Bipolar Disorder,{' '}
                    <strong className="text-white">zero complexes</strong> reach the strict decisive threshold of{' '}
                    <code className="text-fuchsia-300">log₁₀ BF &gt; 3.0</code> (strongest observed coupled interface signal:{' '}
                    <code className="text-amber-300">log₁₀ BF = {Number(portal.max_observed_ppi_bf ?? aggPow.max_observed_ppi_bf ?? 2.72).toFixed(2)}</code>).
                    Paired full-interactome permutation nulls likewise yield{' '}
                    <strong className="text-emerald-300">0 / {aggCal.total_ppi_complexes_permuted.toLocaleString()}</strong> false positives at{' '}
                    <code className="text-emerald-300">log₁₀ BF &gt; 3.0</code>.
                  </p>
                </div>
              </div>
              <div className="mt-4 grid grid-cols-2 sm:grid-cols-4 gap-3 font-mono text-xs">
                {(['height', 'ibd', 'epilepsy', 'bipolar'] as const).map((tk) => {
                  const coh = portal.cohorts?.[tk]
                  if (!coh) return null
                  return (
                    <div key={tk} className="rounded-xl border border-slate-800 bg-slate-950/80 p-3">
                      <div className="text-[10.5px] text-slate-400">{TRAIT_META[tk].label}</div>
                      <div className="mt-1 text-base font-extrabold text-white">0 &gt; 3.0</div>
                      <div className="mt-0.5 text-[10.5px] text-slate-400">
                        Max obs: {coh.max_observed_ppi_bf != null ? Number(coh.max_observed_ppi_bf).toFixed(2) : '—'}
                      </div>
                    </div>
                  )
                })}
              </div>
            </div>
          ) : (
            <div className="rounded-2xl border border-slate-800 bg-[#080d1a] overflow-x-auto">
              <table className="w-full text-left text-xs font-mono">
                <thead className="bg-slate-950/90 text-[11px] text-slate-400 border-b border-slate-800">
                  <tr>
                    <th className="py-2.5 px-3">Trait</th>
                    <th className="py-2.5 px-3">Complex (A ↔ B)</th>
                    <th className="py-2.5 px-3">Source / PDB</th>
                    <th className="py-2.5 px-3">Joint PPI BF</th>
                    <th className="py-2.5 px-3">Beyond Mono</th>
                    <th className="py-2.5 px-3">Chain A / B BF</th>
                    <th className="py-2.5 px-3">Synergy ΔBF</th>
                    <th className="py-2.5 px-3">Chain Polarity</th>
                    <th className="py-2.5 px-3">Top Drivers (A | B)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60">
                  {filteredPpis.map((r, i) => {
                    const tm = TRAIT_META[r.trait] || TRAIT_META.height
                    const syn = Number(r.delta_synergy_log10BF || 0)
                    return (
                      <tr key={`${r.trait}-${r.complex_id}-${i}`} className="hover:bg-slate-900/70">
                        <td className="py-2 px-3">
                          <span className={`px-2 py-0.5 rounded-full text-[10px] border ${tm.pill}`}>{r.group}</span>
                        </td>
                        <td className="py-2 px-3 font-bold text-white whitespace-nowrap">
                          <span className="text-cyan-300">{r.gene1}</span> ↔ <span className="text-fuchsia-300">{r.gene2}</span>
                        </td>
                        <td className="py-2 px-3 text-slate-400 whitespace-nowrap">
                          {r.source === 'AF_Multimer' ? `AF-Multimer (${Number(r.pDockQ || 0).toFixed(2)})` : (r.pdbs || 'PDB_exp')}
                        </td>
                        <td className="py-2 px-3 font-extrabold text-fuchsia-200">{Number(r.log10_BF_ppi_cond_m7).toFixed(2)}</td>
                        <td className={`py-2 px-3 font-bold ${Number(r.log10_BF_ppi_beyond_mono) >= 1.5 ? 'text-emerald-300' : 'text-slate-300'}`}>
                          {Number(r.log10_BF_ppi_beyond_mono) >= 0 ? '+' : ''}{Number(r.log10_BF_ppi_beyond_mono).toFixed(2)}
                        </td>
                        <td className="py-2 px-3 text-slate-300 whitespace-nowrap">
                          {Number(r.log10_BF_chain1_only).toFixed(2)} / {Number(r.log10_BF_chain2_only).toFixed(2)}
                        </td>
                        <td className={`py-2 px-3 font-bold ${syn > 0.2 ? 'text-amber-300' : 'text-slate-400'}`}>
                          {syn >= 0 ? '+' : ''}{syn.toFixed(2)}
                        </td>
                        <td className="py-2 px-3 whitespace-nowrap">
                          {(() => {
                            const s1 = Number(r.z_chain1 || 0)
                            const s2 = Number(r.z_chain2 || 0)
                            const isH = r.trait === 'height'
                            const same = s1 * s2 >= 0
                            const lbl = same
                              ? isH
                                ? s1 < 0 ? 'Both ↓ Shorter' : 'Both ↑ Taller'
                                : s1 >= 0 ? 'Both ↑ Risk' : 'Both ↓ Protect'
                              : 'Opposite'
                            const cls = same
                              ? (isH ? s1 < 0 : s1 >= 0)
                                ? 'bg-rose-500/15 text-rose-300'
                                : 'bg-sky-500/15 text-sky-300'
                              : 'bg-slate-800 text-slate-400'
                            return <span className={`px-1.5 py-0.5 rounded text-[10.5px] font-semibold ${cls}`}>{lbl}</span>
                          })()}
                        </td>
                        <td className="py-2 px-3 text-[10.5px] text-slate-400 max-w-xs truncate" title={`${r.top_vars_1} | ${r.top_vars_2}`}>
                          {r.top_vars_1 || '—'} <span className="text-slate-600">|</span> {r.top_vars_2 || '—'}
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </section>

      {/* Multimer-Only Discovery Catalog */}
      <section id="catalog" className="py-14 border-b border-slate-800/80">
        <div className="max-w-7xl mx-auto px-4 sm:px-6">
          <div className="flex flex-wrap items-end justify-between gap-4 mb-5">
            <div>
              <div className="text-xs font-mono font-bold uppercase tracking-wider text-cyan-400">
                Strict Multimer-Only Discovery Catalog · Multimer log₁₀ BF &gt; 3 &amp; Solo Flat / Mono 3D ≤ 3 ({aggPow.total_unique_multimer_only_gt3 ?? 8} Loci)
              </div>
              <h2 className="font-serif text-2xl sm:text-3xl font-semibold text-white mt-1">
                Inter-Chain PPI, Homomer, Interface &amp; PAE Discoveries Missed by Solo-Gene Scans
              </h2>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <div className="inline-flex rounded-xl border border-slate-800 bg-slate-950 p-0.5 text-xs font-mono">
                {([
                  ['all', `All ${aggPow.total_unique_multimer_only_gt3 ?? 8}`],
                  ['interchain', `Inter-Chain PPI/Homomer (${aggPow.total_interchain_ppi_only_gt3 ?? 5})`],
                  ['pae', `PAE Domains (${aggPow.total_pae_domain_only_gt3 ?? 3})`],
                ] as [ScopeFilter, string][]).map(([val, lbl]) => (
                  <button
                    key={val}
                    type="button"
                    onClick={() => setCatScope(val)}
                    className={`px-2.5 py-1 rounded-lg font-semibold transition ${
                      catScope === val
                        ? 'bg-cyan-500/20 text-cyan-200 border border-cyan-400/40'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    {lbl}
                  </button>
                ))}
              </div>
              <div className="relative">
                <Search className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-2.5" />
                <input
                  value={catQuery}
                  onChange={(e) => setCatQuery(e.target.value)}
                  placeholder="Search gene / partner..."
                  className="pl-8 pr-3 py-1.5 rounded-lg bg-slate-900 border border-slate-700 text-xs font-mono text-slate-200 w-44"
                />
              </div>
              <select value={catTrait} onChange={(e) => setCatTrait(e.target.value)} className="rounded-lg bg-slate-900 border border-slate-700 px-3 py-1.5 text-xs font-mono text-slate-200">
                <option value="all">All Traits</option>
                <option value="height">Standing Height (5)</option>
                <option value="ibd">IBD / CD (2)</option>
                <option value="epilepsy">Epilepsy (1)</option>
              </select>
            </div>
          </div>

          <div className="rounded-2xl border border-slate-800 bg-[#080d1a] overflow-x-auto">
            <table className="w-full text-left text-xs font-mono">
              <thead className="bg-slate-950/90 text-[11px] text-slate-400 border-b border-slate-800">
                <tr>
                  <th className="py-2.5 px-3">Trait</th>
                  <th className="py-2.5 px-3">Gene</th>
                  <th className="py-2.5 px-3">Multimer Channel &amp; Partner / Domain</th>
                  <th className="py-2.5 px-3 text-right">Solo Flat (≤3)</th>
                  <th className="py-2.5 px-3 text-right">Solo Mono 3D (≤3)</th>
                  <th className="py-2.5 px-3 text-right text-emerald-300">Multimer BF (&gt;3)</th>
                  <th className="py-2.5 px-3 text-right">LOVO</th>
                  <th className="py-2.5 px-3">Top Interface / Domain Drivers</th>
                  <th className="py-2.5 px-3 text-right">3D</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {filteredCatalog.map((r, i) => {
                  const tm = TRAIT_META[r.trait] || TRAIT_META.height
                  const chMeta = CHANNEL_BADGE[r.dominant_channel || ''] || {
                    label: r.dominant_channel || 'Multimer',
                    cls: 'bg-slate-800 text-slate-300 border-slate-700',
                  }
                  const partnerLabel = r.top_partner_gene === 'P62799' ? 'Histone H4 (P62799)' : r.top_partner_gene
                  const has3D = spotByTraitGene.has(`${r.trait}:${r.gene_name}`)
                  return (
                    <tr key={`${r.trait}-${r.gene_name}-${i}`} className="hover:bg-slate-900/70">
                      <td className="py-2 px-3">
                        <span className={`px-2 py-0.5 rounded-full text-[10px] border ${tm.pill}`}>{r.group}</span>
                      </td>
                      <td className="py-2 px-3 font-bold text-white whitespace-nowrap">
                        {r.gene_name}
                        <span className={`ml-1.5 px-1.5 py-0.5 rounded text-[9px] font-bold ${
                          r.is_interchain_ppi
                            ? 'bg-fuchsia-500/20 text-fuchsia-200'
                            : 'bg-cyan-500/20 text-cyan-200'
                        }`}>
                          {r.is_interchain_ppi ? 'PPI/IFACE' : 'PAE'}
                        </span>
                      </td>
                      <td className="py-2 px-3 text-slate-300 max-w-[260px] truncate" title={`${chMeta.label}: ${partnerLabel}`}>
                        <span className={`px-1.5 py-0.5 rounded border text-[10px] font-bold ${chMeta.cls}`}>{chMeta.label}</span>
                        <span className="text-slate-500"> · </span>
                        <span>{partnerLabel}</span>
                      </td>
                      <td className="py-2 px-3 text-right text-slate-400">{Number(r.log10_BF_flat).toFixed(2)}</td>
                      <td className="py-2 px-3 text-right text-sky-300">{Number(r.log10_BF_mono_unified).toFixed(2)}</td>
                      <td className="py-2 px-3 text-right font-extrabold text-emerald-300">
                        {fmtMultimerBf(Number(r.best_multimer_bf))}
                      </td>
                      <td className="py-2 px-3 text-right text-slate-400">
                        {r.top_iface_lovo !== '' && r.top_iface_lovo != null ? Number(r.top_iface_lovo).toFixed(2) : '—'}
                      </td>
                      <td className="py-2 px-3 text-[10.5px] text-slate-400 max-w-xs truncate" title={r.top_iface_variants}>
                        {r.top_iface_variants || '—'}
                      </td>
                      <td className="py-2 px-3 text-right">
                        {has3D ? (
                          <button
                            type="button"
                            onClick={() => jumpTo3D(r.trait, r.gene_name)}
                            className="rounded-lg border border-fuchsia-400/40 bg-fuchsia-500/15 px-2 py-0.5 text-[10px] font-bold text-fuchsia-200 hover:bg-fuchsia-500/30 transition"
                          >
                            3D View
                          </button>
                        ) : (
                          <span className="text-slate-600">—</span>
                        )}
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      {/* 6 Publication Figures Gallery */}
      <section id="figures" className="py-14 border-b border-slate-800/80 bg-slate-950/40">
        <div className="max-w-7xl mx-auto px-4 sm:px-6">
          <div className="text-xs font-mono font-bold uppercase tracking-wider text-cyan-400">Publication Figures (300 DPI)</div>
          <h2 className="font-serif text-2xl sm:text-3xl font-semibold text-white mt-1 mb-6">
            Six Main-Text Figures
          </h2>
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-5">
            {FIGURES.map((fig) => (
              <div
                key={fig.id}
                onClick={() => setLightboxFig(fig)}
                className="group cursor-pointer rounded-2xl border border-slate-800 bg-[#080d1a] overflow-hidden hover:border-cyan-400/50 transition"
              >
                <div className="bg-white p-2">
                  <img src={fig.file} alt={fig.title} className="w-full h-52 object-contain group-hover:scale-[1.01] transition" loading="lazy" />
                </div>
                <div className="p-4">
                  <div className="text-xs font-bold text-white leading-snug">{fig.title}</div>
                  <p className="text-[11.5px] text-slate-400 mt-1.5 leading-relaxed line-clamp-3">{fig.caption}</p>
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Mathematical Formulation & Manuscript Section */}
      <section id="methods" className="py-14 border-b border-slate-800/80">
        <div className="max-w-7xl mx-auto px-4 sm:px-6">
          <div className="text-xs font-mono font-bold uppercase tracking-wider text-emerald-400">Statistical Genetics &amp; Structural Formulation</div>
          <h2 className="font-serif text-2xl sm:text-3xl font-semibold text-white mt-1">
            PAE-Weighted Geometry, Double-Conditioned Quaternary Models &amp; Exact Cross-Chain Schur Coupling
          </h2>

          <div className="mt-6 grid grid-cols-1 lg:grid-cols-3 gap-5">
            <div className="rounded-2xl border border-slate-800 bg-[#080d1a] p-5">
              <div className="text-xs font-mono font-bold text-emerald-300 uppercase">1 · PAE-Weighted 3D Distance Metric</div>
              <div className="my-4 p-3 rounded-xl bg-slate-950 border border-slate-800 overflow-x-auto text-center">
                <MathTex
                  display
                  tex={String.raw`D^{\mathrm{PAE}}_{r,s} = \sqrt{d_{r,s}^2 + \overline{\mathrm{PAE}}_{r,s}^2}`}
                />
              </div>
              <p className="text-xs text-slate-300 leading-relaxed">
                Within rigid structural domains (empirical median <MathTex tex={String.raw`\mathrm{PAE} = 4.0\,\text{\AA}`} />),{' '}
                <MathTex tex={String.raw`D^{\mathrm{PAE}}`} /> preserves true 3D packing; across flexible disordered linkers (median{' '}
                <MathTex tex={String.raw`16.0\,\text{\AA}`} />), it automatically prunes phantom Euclidean proximity while isolating rigidly docked inter-domain latches.
              </p>
            </div>

            <div className="rounded-2xl border border-slate-800 bg-[#080d1a] p-5">
              <div className="text-xs font-mono font-bold text-cyan-300 uppercase">2 · Strictly Beyond Monomer 3D Pockets</div>
              <div className="my-4 p-3 rounded-xl bg-slate-950 border border-slate-800 overflow-x-auto text-center">
                <MathTex
                  display
                  tex={String.raw`\log_{10}\mathrm{BF}_{\mathrm{quat}\setminus\mathrm{mono}} = \log_{10}\frac{p(\mathbf{y}\mid M_7, \psi^{\mathrm{mono}*}, \psi^{\mathrm{Q}}_c)}{p(\mathbf{y}\mid M_7, \psi^{\mathrm{mono}*})}`}
                />
              </div>
              <p className="text-xs text-slate-300 leading-relaxed">
                Each quaternary channel (Q1 Heteromeric PPI, Q2 Homomer Assembly, Q3 Protein–DNA/RNA, Q4 PAE Domain) is double-conditioned on both full non-spatial covariates{' '}
                <MathTex tex={String.raw`M_7`} /> and the winning monomer AlphaFold pocket <MathTex tex={String.raw`\psi^{\mathrm{mono}*}`} />, achieving empirical permutation FPR{' '}
                <code className="text-cyan-300">{aggCal.agg_quat_beyond_mono_fpr.toFixed(5)}</code> across {aggCal.total_single_gene_permuted.toLocaleString()} permuted tests.
              </p>
            </div>

            <div className="rounded-2xl border border-slate-800 bg-[#080d1a] p-5">
              <div className="text-xs font-mono font-bold text-fuchsia-300 uppercase">3 · Coupled Cross-Gene PPI Schur Identity</div>
              <div className="my-4 p-3 rounded-xl bg-slate-950 border border-slate-800 overflow-x-auto text-center">
                <MathTex
                  display
                  tex={String.raw`U_{A\leftrightarrow B} = U_A \pm U_B,\quad I_{A\leftrightarrow B} = I_A + I_B`}
                />
              </div>
              <p className="text-xs text-slate-300 leading-relaxed">
                Exploiting zero inter-gene LD, the joint marginal likelihood of a shared interface slope <MathTex tex={String.raw`\gamma_{A\leftrightarrow B}`} /> across facing surfaces{' '}
                <MathTex tex={String.raw`V_A \cup V_B`} /> factors cleanly via block-bordered-diagonal Schur complements—verified by exact full joint Newton-Raphson in case–control cohorts and algebraically exact under DerSimonian–Laird random effects for Standing Height.
              </p>
            </div>
          </div>
        </div>
      </section>

      {/* Paper2Agent MCP Section */}
      <section id="paper2agent" className="py-14 border-b border-slate-800/80 bg-slate-950/50">
        <div className="max-w-7xl mx-auto px-4 sm:px-6">
          <div className="flex flex-wrap items-end justify-between gap-4 mb-6">
            <div>
              <div className="text-xs font-mono font-bold uppercase tracking-wider text-purple-300">
                Paper2Agent Model Context Protocol (MCP) · Zero External Dependencies
              </div>
              <h2 className="font-serif text-2xl sm:text-3xl font-semibold text-white mt-1">
                Connect AI Agents Directly to All Biological Assemblies, PPIs &amp; PAE Matrices
              </h2>
            </div>
            <div className="flex flex-wrap gap-2">
              <a href="./paper2agent/metadata.json" target="_blank" rel="noreferrer" className="px-3 py-1.5 rounded-lg bg-slate-900 border border-slate-700 text-xs font-mono text-slate-300 hover:text-white">
                metadata.json ↗
              </a>
              <a href="./llms.txt" target="_blank" rel="noreferrer" className="px-3 py-1.5 rounded-lg bg-slate-900 border border-slate-700 text-xs font-mono text-slate-300 hover:text-white">
                llms.txt ↗
              </a>
              <a href="https://github.com/marivascruz/multimer-interface-metaregression" target="_blank" rel="noreferrer" className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg bg-purple-500/15 border border-purple-400/40 text-xs font-mono text-purple-200 hover:bg-purple-500/25">
                <GitBranch className="w-3.5 h-3.5" /> GitHub Repo ↗
              </a>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            <div className="rounded-2xl border border-purple-500/30 bg-[#080d1a] p-5">
              <div className="flex items-center justify-between mb-2">
                <span className="inline-flex items-center gap-1.5 text-xs font-mono font-bold text-purple-300">
                  <Terminal className="w-3.5 h-3.5" /> One-Line Claude Code Registration
                </span>
                <button
                  type="button"
                  onClick={() => copyText('claude', claudeCmd)}
                  className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md bg-slate-900 border border-slate-700 text-[11px] font-mono text-slate-300 hover:text-white"
                >
                  {copiedKey === 'claude' ? <><Check className="w-3 h-3 text-emerald-400" /> Copied</> : <><Copy className="w-3 h-3" /> Copy</>}
                </button>
              </div>
              <pre className="p-3 rounded-xl bg-slate-950 border border-slate-800 text-[11px] font-mono text-cyan-200 overflow-x-auto">{claudeCmd}</pre>

              <div className="flex items-center justify-between mt-4 mb-2">
                <span className="text-xs font-mono font-bold text-slate-300">Cursor / Claude Desktop / Antigravity JSON</span>
                <button
                  type="button"
                  onClick={() => copyText('json', mcpJson)}
                  className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md bg-slate-900 border border-slate-700 text-[11px] font-mono text-slate-300 hover:text-white"
                >
                  {copiedKey === 'json' ? <><Check className="w-3 h-3 text-emerald-400" /> Copied</> : <><Copy className="w-3 h-3" /> Copy</>}
                </button>
              </div>
              <pre className="p-3 rounded-xl bg-slate-950 border border-slate-800 text-[11px] font-mono text-slate-300 overflow-x-auto">{mcpJson}</pre>
            </div>

            <div className="rounded-2xl border border-slate-800 bg-[#080d1a] p-5">
              <div className="inline-flex items-center gap-1.5 text-xs font-mono font-bold text-emerald-300 mb-3">
                <ShieldCheck className="w-4 h-4" /> 7 Verified Executable MCP Tools · 4 Resources · 3 Prompts
              </div>
              <div className="space-y-2 text-xs font-mono">
                {[
                  ['get_multimer_atlas_and_calibration()', 'Atlas counts, empirical PAE calibration & 8 permutation null FPRs'],
                  ['compare_3way_flat_mono_quaternary()', '3-way head-to-head Flat → Monomer 3D → Quaternary & Coupled PPIs'],
                  ['search_quaternary_interface_discoveries()', 'Filter single-gene Hetero PPI, Homomer, DNA/RNA & PAE hits'],
                  ['search_coupled_ppi_complexes()', 'Query cross-gene A↔B facing-surface complexes & synergy ΔBF'],
                  ['list_available_3d_complexes()', 'List all exported multi-chain 3D assemblies & PAE heatmaps'],
                  ['inspect_3d_multimer_complex()', 'Inspect Chain A/B bridges, PAE domains & per-mutation drivers'],
                  ['compute_pae_weighted_distance_demo()', 'Live D_PAE linker-pruning & cross-chain Schur synergy calculator'],
                ].map(([fn, desc]) => (
                  <div key={fn} className="p-2.5 rounded-xl bg-slate-950/90 border border-slate-800/80">
                    <div className="text-cyan-300 font-bold">{fn}</div>
                    <div className="text-[11px] font-sans text-slate-400 mt-0.5">{desc}</div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Footer */}
      <footer className="py-10 bg-[#050811] text-xs text-slate-400">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 flex flex-wrap items-center justify-between gap-4">
          <div>
            <strong className="text-slate-200">Manuel A. Rivas · Rivas Lab</strong> — Department of Biomedical Data Science, Stanford University School of Medicine
          </div>
          <div className="flex flex-wrap gap-5">
            <a href="https://marivascruz.github.io/" className="hover:text-cyan-300">Rivas Lab Portal</a>
            <a href="https://marivascruz.github.io/#paper2agent" className="hover:text-purple-300">Unified Paper2Agent Hub</a>
            <a href="https://github.com/marivascruz/multimer-interface-metaregression" target="_blank" rel="noreferrer" className="hover:text-cyan-300">GitHub ↗</a>
          </div>
        </div>
      </footer>

      {/* Figure Lightbox Modal */}
      {lightboxFig && (
        <div
          className="fixed inset-0 z-50 bg-black/85 backdrop-blur-sm flex items-center justify-center p-4"
          onClick={() => setLightboxFig(null)}
        >
          <div
            className="max-w-5xl w-full rounded-2xl border border-slate-700 bg-[#080d1a] overflow-hidden shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between px-4 py-3 border-b border-slate-800">
              <div className="text-sm font-bold text-white">{lightboxFig.title}</div>
              <button type="button" onClick={() => setLightboxFig(null)} className="p-1 rounded-lg bg-slate-900 text-slate-300 hover:text-white">
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="bg-white p-3 max-h-[75vh] overflow-auto">
              <img src={lightboxFig.file} alt={lightboxFig.title} className="w-full h-auto object-contain" />
            </div>
            <div className="p-4 text-xs text-slate-300 leading-relaxed">{lightboxFig.caption}</div>
          </div>
        </div>
      )}
    </div>
  )
}
