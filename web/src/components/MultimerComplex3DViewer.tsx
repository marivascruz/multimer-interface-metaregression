import React, { useEffect, useMemo, useRef, useState } from 'react'
import { Eye, EyeOff, Layers, Play, Pause, RotateCcw } from 'lucide-react'

export type ComplexEffectDirection = 'risk' | 'protective' | 'shorter' | 'taller' | 'neutral'

export interface ComplexVariant {
  aa_change: string
  aa_pos: number
  chain: 'A' | 'B'
  coord: [number, number, number]
  in_interface: boolean
  dist_partner_A?: number | null
  am?: number | null
  ddg?: number | null
  esm1b?: number | null
  beta?: number | null
  beta_sd?: number | null
  beta_cm?: number | null
  n_carriers?: number | null
  z?: number | null // legacy internal field — never rendered
  y?: number | null
  c?: number | null
  cases?: number | null
  ctrls?: number | null
  an_case?: number | null
  an_ctrl?: number | null
  af_case?: number | null
  af_ctrl?: number | null
  odds_ratio?: number | null
  odds_ratio_obs?: number | null
  odds_ratio_bayes?: number | null
  prob_risk?: number | null
  prob_protect?: number | null
  log10_bf_var?: number | null
  effect_direction?: ComplexEffectDirection
  effect_text?: string | null
  magnitude: number
  direction: number | ComplexEffectDirection
  dom_id?: number
}

export interface MultimerComplex3DData {
  id: string
  kind: 'hetero_ppi' | 'homomer' | 'dna_rna' | 'pae_domain' | 'coupled_ppi'
  trait: string
  group: string
  gene1: string
  gene2: string
  uniprot1: string
  uniprot2?: string
  pdb_source: string
  pdb_id: string
  subunit_class?: string
  pDockQ?: number | null
  is_quant: boolean
  metrics: {
    log10_BF_flat?: number
    log10_BF_mono_cond?: number
    log10_BF_mono_unified?: number
    log10_BF_quat_spatial?: number
    log10_BF_quat_cond?: number
    log10_BF_quat_beyond_mono?: number
    log10_BF_quat_unified?: number
    log10_BF_q1_hetero?: number
    log10_BF_q2_homomer?: number
    log10_BF_q3_dnarna?: number
    log10_BF_q4_pae?: number
    best_multimer_bf?: number
    best_quat_ch?: string
    is_interchain_ppi?: boolean
    log10_BF_ppi_cond_m7?: number | null
    log10_BF_ppi_beyond_mono?: number | null
    delta_synergy_log10BF?: number | null
    z_chain1?: number | null
    z_chain2?: number | null
    dominant_channel?: string
    top_iface_lovo?: number | null
    n_rigid_domains?: number
    pae_source?: string
  }
  chain_a_coords: [number, number, number][]
  chain_a_res: number[]
  chain_a_dom: number[]
  chain_a_iface_res: number[]
  chain_b_label: string
  chain_b_type: 'protein' | 'homomer' | 'dna' | 'rna' | 'none'
  chain_b_coords: [number, number, number][]
  chain_b_res: number[]
  chain_b_iface_res: number[]
  contact_bridges: [[number, number, number], [number, number, number]][]
  variants: ComplexVariant[]
  pae_heatmap?: {
    size: number
    L: number
    source: string
    values: number[][]
    variant_bins?: { bin: number; label: string; is_iface: boolean }[]
  } | null
}

type ViewMode = 'chains' | 'interface' | 'pae_domains'

const DOM_COLORS = ['#64748b', '#38bdf8', '#a855f7', '#2dd4bf', '#f59e0b', '#fb7185', '#4ade80']

function isFiniteNum(v: unknown): v is number {
  return typeof v === 'number' && Number.isFinite(v)
}

export function formatAfPct(af: number): string {
  const pct = af * 100
  if (pct <= 0) return '0%'
  if (pct >= 0.1) return `${pct.toFixed(2)}%`
  if (pct >= 0.01) return `${pct.toFixed(3)}%`
  if (pct >= 0.001) return `${pct.toFixed(4)}%`
  return `${pct.toExponential(1)}%`
}

export function formatOddsRatio(orVal: number): string {
  if (orVal >= 100) return 'OR >99×'
  if (orVal < 1.0) return `OR ${orVal.toFixed(2)}×`
  return `OR ${orVal.toFixed(1)}×`
}

function resolveComplexOrInfo(v: ComplexVariant): {
  cases: number | null
  ctrls: number | null
  isCaseOnly: boolean
  isCtrlOnly: boolean
  orPrimary: number | null
  orObs: number | null
  orBayes: number | null
} {
  const cases = isFiniteNum(v.cases) ? v.cases : isFiniteNum(v.y) ? v.y : null
  const ctrls = isFiniteNum(v.ctrls) ? v.ctrls : isFiniteNum(v.c) ? v.c : null
  const isCaseOnly = cases !== null && ctrls !== null && cases >= 1 && ctrls === 0
  const isCtrlOnly = cases !== null && ctrls !== null && cases === 0 && ctrls >= 1
  const orObs = isFiniteNum(v.odds_ratio_obs) ? v.odds_ratio_obs : null
  const orBayes = isFiniteNum(v.odds_ratio_bayes) ? v.odds_ratio_bayes : null
  const bothNonZero = cases !== null && ctrls !== null && cases >= 1 && ctrls >= 1
  const orPrimary = bothNonZero
    ? orObs ?? (isFiniteNum(v.odds_ratio) ? v.odds_ratio : orBayes)
    : isFiniteNum(v.odds_ratio)
      ? v.odds_ratio
      : orBayes ?? orObs
  return { cases, ctrls, isCaseOnly, isCtrlOnly, orPrimary, orObs, orBayes }
}

/** 3-way Bayesian direction: honors backend 'neutral' first, and guards against AF sign inversion */
export function resolveVariantDirection(
  v: ComplexVariant,
  isQuant: boolean
): ComplexEffectDirection {
  if (!isQuant) {
    const afCase: number | null = isFiniteNum(v.af_case) ? v.af_case : null
    const afCtrl: number | null = isFiniteNum(v.af_ctrl) ? v.af_ctrl : null

    if (v.effect_direction === 'neutral' || v.direction === 0 || v.direction === 'neutral') {
      return 'neutral'
    }
    if (v.effect_direction === 'risk' || v.direction === 'risk' || v.direction === 1) {
      if (afCase !== null && afCtrl !== null && afCase <= afCtrl) return 'neutral'
      return 'risk'
    }
    if (v.effect_direction === 'protective' || v.direction === 'protective' || v.direction === -1) {
      if (afCase !== null && afCtrl !== null && afCase >= afCtrl) return 'neutral'
      return 'protective'
    }
    if (afCase !== null && afCtrl !== null && afCase !== afCtrl) {
      return afCase > afCtrl ? 'risk' : 'protective'
    }
    const { orPrimary } = resolveComplexOrInfo(v)
    if (orPrimary !== null && orPrimary !== 1.0) {
      return orPrimary > 1.0 ? 'risk' : 'protective'
    }
    return 'neutral'
  }
  if (v.effect_direction === 'neutral' || v.direction === 0 || v.direction === 'neutral') {
    return 'neutral'
  }
  const b = isFiniteNum(v.beta_cm)
    ? v.beta_cm
    : isFiniteNum(v.beta_sd)
      ? v.beta_sd
      : isFiniteNum(v.beta)
        ? v.beta
        : null
  if (b !== null) return b < 0 ? 'shorter' : b > 0 ? 'taller' : 'neutral'
  if (v.effect_direction) return v.effect_direction
  if (typeof v.direction === 'string') return v.direction
  if (isFiniteNum(v.direction)) return v.direction < 0 ? 'shorter' : v.direction > 0 ? 'taller' : 'neutral'
  return 'neutral'
}

export function directionLabel(dir: ComplexEffectDirection): string {
  switch (dir) {
    case 'risk':
      return '↑ Risk'
    case 'protective':
      return '↓ Protect'
    case 'shorter':
      return '↓ Shorter'
    case 'taller':
      return '↑ Taller'
    default:
      return 'Neutral'
  }
}

export function directionColorHex(dir: ComplexEffectDirection): string {
  if (dir === 'risk' || dir === 'shorter') return '#fb7185' // coral-red risk / shorter
  if (dir === 'protective') return '#38bdf8' // sky-teal protective
  if (dir === 'taller') return '#34d399' // emerald taller
  return '#64748b' // muted slate neutral
}

export function formatVariantClinical(
  v: ComplexVariant,
  isQuant: boolean
): { primary: string; detail: string | null; bayesDetail: string | null } {
  if (isQuant) {
    const sd = isFiniteNum(v.beta_sd) ? v.beta_sd : isFiniteNum(v.beta) ? v.beta : null
    const cm = isFiniteNum(v.beta_cm) ? v.beta_cm : sd !== null ? sd * 6.5 : null
    const primary =
      sd !== null && cm !== null
        ? `${cm >= 0 ? '+' : '−'}${Math.abs(cm).toFixed(1)} cm (${sd >= 0 ? '+' : '−'}${Math.abs(sd).toFixed(2)} SD)`
        : cm !== null
          ? `${cm >= 0 ? '+' : '−'}${Math.abs(cm).toFixed(1)} cm`
          : sd !== null
            ? `${sd >= 0 ? '+' : '−'}${Math.abs(sd).toFixed(2)} SD`
            : v.effect_text || directionLabel(resolveVariantDirection(v, true))
    const detail = isFiniteNum(v.n_carriers)
      ? v.n_carriers === 1
        ? '1 carrier'
        : `${v.n_carriers} carriers`
      : null
    return { primary, detail, bayesDetail: null }
  }

  const dir = resolveVariantDirection(v, false)
  const { cases, ctrls, isCaseOnly, isCtrlOnly, orPrimary, orBayes } = resolveComplexOrInfo(v)
  const counts = cases !== null && ctrls !== null ? `${cases}:${ctrls}` : null
  const afText =
    isFiniteNum(v.af_case) && isFiniteNum(v.af_ctrl)
      ? `Case ${formatAfPct(v.af_case)} vs Ctrl ${formatAfPct(v.af_ctrl)}`
      : null

  if (isCaseOnly) {
    const primary =
      orPrimary !== null
        ? `Case-only ${cases}:0 · Post. ${formatOddsRatio(orPrimary)}`
        : `Case-only ${cases}:0`
    return { primary, detail: afText, bayesDetail: null }
  }
  if (isCtrlOnly) {
    const primary =
      dir === 'neutral'
        ? orPrimary !== null
          ? `Neutral (0:${ctrls} ctrl-only · Post. ${formatOddsRatio(orPrimary)})`
          : `Neutral (0:${ctrls} ctrl-only)`
        : orPrimary !== null
          ? `Ctrl-only 0:${ctrls} · Post. ${formatOddsRatio(orPrimary)}`
          : `Ctrl-only 0:${ctrls}`
    return { primary, detail: afText, bayesDetail: null }
  }

  const primary =
    dir === 'neutral'
      ? orPrimary !== null
        ? `Neutral (${formatOddsRatio(orPrimary)})`
        : 'Neutral'
      : orPrimary !== null
        ? formatOddsRatio(orPrimary)
        : v.effect_text || (counts ? `${counts}` : directionLabel(dir))
  const detail =
    afText && counts ? `${afText} (${counts})` : afText || (counts ? `Cases:Ctrls ${counts}` : null)
  const bayesDetail = orBayes !== null ? `Bayes Post. ${formatOddsRatio(orBayes)}` : null
  return { primary, detail, bayesDetail }
}

export function formatVariantPill(v: ComplexVariant, isQuant: boolean): string {
  const dir = resolveVariantDirection(v, isQuant)
  if (isQuant) {
    const sd = isFiniteNum(v.beta_sd) ? v.beta_sd : isFiniteNum(v.beta) ? v.beta : null
    const cm = isFiniteNum(v.beta_cm) ? v.beta_cm : sd !== null ? sd * 6.5 : null
    if (cm !== null) {
      const arrow = cm < 0 ? '↓' : cm > 0 ? '↑' : ''
      return `${cm >= 0 ? '+' : '−'}${Math.abs(cm).toFixed(1)} cm${arrow ? ` ${arrow}` : ''}`
    }
    return directionLabel(dir)
  }
  const { cases, ctrls, isCaseOnly, isCtrlOnly, orPrimary } = resolveComplexOrInfo(v)
  if (dir === 'neutral') {
    if (isCtrlOnly && orPrimary !== null) return `Neutral (0:${ctrls} · Post. ${formatOddsRatio(orPrimary)})`
    return orPrimary !== null ? `Neutral (${formatOddsRatio(orPrimary)})` : 'Neutral'
  }
  const arrow = dir === 'risk' ? '↑' : dir === 'protective' ? '↓' : ''
  if (isCaseOnly) {
    return orPrimary !== null
      ? `Case-only ${cases}:0 · Post. ${formatOddsRatio(orPrimary)}${arrow ? ` ${arrow}` : ''}`
      : `Case-only ${cases}:0${arrow ? ` ${arrow}` : ''}`
  }
  if (isCtrlOnly) {
    return orPrimary !== null
      ? `Ctrl-only 0:${ctrls} · Post. ${formatOddsRatio(orPrimary)}${arrow ? ` ${arrow}` : ''}`
      : `Ctrl-only 0:${ctrls}${arrow ? ` ${arrow}` : ''}`
  }
  if (orPrimary !== null) {
    return `${formatOddsRatio(orPrimary)}${arrow ? ` ${arrow}` : ''}`
  }
  if (cases !== null && ctrls !== null) return `${cases}:${ctrls}${arrow ? ` ${arrow}` : ''}`
  return directionLabel(dir)
}

export const MultimerComplex3DViewer: React.FC<{
  data: MultimerComplex3DData
  highlightedKey?: string | null
}> = ({ data, highlightedKey = null }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const paeRef = useRef<HTMLCanvasElement | null>(null)
  const [viewMode, setViewMode] = useState<ViewMode>('chains')
  const [showPartner, setShowPartner] = useState<boolean>(true)
  const [showBridges, setShowBridges] = useState<boolean>(true)
  const [autoSpin, setAutoSpin] = useState<boolean>(true)
  const [hovered, setHovered] = useState<ComplexVariant | null>(null)
  const [rot, setRot] = useState<{ yaw: number; pitch: number }>({ yaw: 0.45, pitch: 0.24 })
  const dragRef = useRef<{ active: boolean; x: number; y: number }>({ active: false, x: 0, y: 0 })
  const projectedRef = useRef<{ x: number; y: number; r: number; v: ComplexVariant }[]>([])

  // Auto-select PAE domains view for Q4 PAE complexes, chains view for multi-chain assemblies
  useEffect(() => {
    setViewMode(data.kind === 'pae_domain' ? 'pae_domains' : 'chains')
    setShowPartner(true)
    setHovered(null)
  }, [data.id, data.kind])

  // Compute bounding center & radius across all coordinates
  const bounds = useMemo(() => {
    const pts: [number, number, number][] = [
      ...data.chain_a_coords,
      ...(data.chain_b_coords || []),
    ]
    if (!pts.length) return { center: [0, 0, 0] as [number, number, number], scale: 1 }
    let sx = 0, sy = 0, sz = 0
    for (const p of pts) { sx += p[0]; sy += p[1]; sz += p[2] }
    const cx = sx / pts.length, cy = sy / pts.length, cz = sz / pts.length
    let maxR = 12
    for (const p of pts) {
      const r = Math.hypot(p[0] - cx, p[1] - cy, p[2] - cz)
      if (r > maxR) maxR = r
    }
    return { center: [cx, cy, cz] as [number, number, number], scale: maxR }
  }, [data])

  const ifaceSetA = useMemo(() => new Set(data.chain_a_iface_res || []), [data])
  const ifaceSetB = useMemo(() => new Set(data.chain_b_iface_res || []), [data])

  // Auto-spin loop
  useEffect(() => {
    if (!autoSpin) return
    let raf = 0
    let last = performance.now()
    const tick = (now: number) => {
      const dt = (now - last) / 1000
      last = now
      if (!dragRef.current.active) {
        setRot((r) => ({ ...r, yaw: r.yaw + dt * 0.36 }))
      }
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [autoSpin])

  // Render 3D multi-chain biological assembly on HTML5 canvas
  useEffect(() => {
    const cvs = canvasRef.current
    if (!cvs) return
    const ctx = cvs.getContext('2d')
    if (!ctx) return
    const dpr = window.devicePixelRatio || 1
    const W = cvs.clientWidth || 680
    const H = cvs.clientHeight || 440
    if (cvs.width !== Math.round(W * dpr) || cvs.height !== Math.round(H * dpr)) {
      cvs.width = Math.round(W * dpr)
      cvs.height = Math.round(H * dpr)
    }
    ctx.save()
    ctx.scale(dpr, dpr)

    // Deep dark 3B1B backdrop + subtle grid
    ctx.fillStyle = '#050814'
    ctx.fillRect(0, 0, W, H)
    ctx.strokeStyle = 'rgba(30, 41, 59, 0.32)'
    ctx.lineWidth = 1
    for (let x = 0; x < W; x += 36) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke() }
    for (let y = 0; y < H; y += 36) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke() }

    const [cx, cy, cz] = bounds.center
    const scalePx = (Math.min(W, H) * 0.43) / Math.max(bounds.scale, 1)
    const cyaw = Math.cos(rot.yaw), syaw = Math.sin(rot.yaw)
    const cp = Math.cos(rot.pitch), sp = Math.sin(rot.pitch)

    const proj = (p: [number, number, number]): [number, number, number] => {
      const x0 = p[0] - cx, y0 = p[1] - cy, z0 = p[2] - cz
      const x1 = cyaw * x0 + syaw * z0
      const z1 = -syaw * x0 + cyaw * z0
      const y2 = cp * y0 - sp * z1
      const z2 = sp * y0 + cp * z1
      const persp = 1.0 / (1.0 + z2 / (bounds.scale * 3.8 + 40))
      return [W * 0.5 + x1 * scalePx * persp, H * 0.5 - y2 * scalePx * persp, z2]
    }

    const drawChain = (
      coords: [number, number, number][],
      resIds: number[],
      domIds: number[],
      ifaceSet: Set<number>,
      isB: boolean,
    ) => {
      if (!coords || coords.length < 2) return
      const pts = coords.map(proj)
      for (let i = 0; i < coords.length - 1; i++) {
        const jump = Math.hypot(
          coords[i + 1][0] - coords[i][0],
          coords[i + 1][1] - coords[i][1],
          coords[i + 1][2] - coords[i][2],
        )
        if (jump > 14.0) continue
        const inIf = ifaceSet.has(resIds[i]) || ifaceSet.has(resIds[i + 1])
        let color = '#475569'
        let lw = 1.6
        if (isB) {
          if (data.chain_b_type === 'dna' || data.chain_b_type === 'rna') {
            color = inIf ? '#34d399' : '#10b981'
            lw = inIf ? 3.4 : 2.5
          } else if (data.chain_b_type === 'homomer') {
            color = inIf ? '#fbbf24' : 'rgba(245, 158, 11, 0.45)'
            lw = inIf ? 3.0 : 1.7
          } else {
            color = inIf ? '#e879f9' : 'rgba(192, 132, 252, 0.42)'
            lw = inIf ? 3.0 : 1.7
          }
        } else {
          if (viewMode === 'pae_domains') {
            const did = domIds[i] || 0
            color = DOM_COLORS[did % DOM_COLORS.length]
            lw = did > 0 ? 2.2 : 1.1
          } else if (viewMode === 'interface') {
            color = inIf ? '#2dd4bf' : 'rgba(71, 85, 105, 0.45)'
            lw = inIf ? 3.2 : 1.3
          } else {
            color = inIf ? '#38bdf8' : 'rgba(100, 116, 139, 0.55)'
            lw = inIf ? 3.0 : 1.6
          }
        }
        ctx.strokeStyle = color
        ctx.lineWidth = lw
        ctx.beginPath()
        ctx.moveTo(pts[i][0], pts[i][1])
        ctx.lineTo(pts[i + 1][0], pts[i + 1][1])
        ctx.stroke()
      }
    }

    if (showPartner && data.chain_b_coords && data.chain_b_coords.length >= 2) {
      drawChain(data.chain_b_coords, data.chain_b_res || [], [], ifaceSetB, true)
    }

    if (showPartner && showBridges && data.contact_bridges && data.contact_bridges.length > 0) {
      ctx.save()
      ctx.setLineDash([4, 4])
      ctx.strokeStyle = 'rgba(250, 204, 21, 0.55)'
      ctx.lineWidth = 1.2
      for (const [pA, pB] of data.contact_bridges) {
        const [x1, y1] = proj(pA)
        const [x2, y2] = proj(pB)
        ctx.beginPath()
        ctx.moveTo(x1, y1)
        ctx.lineTo(x2, y2)
        ctx.stroke()
      }
      ctx.restore()
    }

    drawChain(data.chain_a_coords, data.chain_a_res || [], data.chain_a_dom || [], ifaceSetA, false)

    // Depth-sorted variants colored strictly by exact sample-size-adjusted direction
    const visibleVars = (data.variants || []).filter((v) => showPartner || v.chain === 'A')
    const mappedV = visibleVars.map((v) => {
      const [px, py, pz] = proj(v.coord)
      return { v, px, py, pz }
    })
    mappedV.sort((a, b) => a.pz - b.pz)

    const projList: { x: number; y: number; r: number; v: ComplexVariant }[] = []
    for (const item of mappedV) {
      const { v, px, py } = item
      const dir = resolveVariantDirection(v, data.is_quant)
      const isNeutral = dir === 'neutral'
      const dirCol = directionColorHex(dir)
      const vKey = `${v.chain}-${v.aa_change}`
      const isHighlight = highlightedKey === vKey || hovered?.aa_change === v.aa_change
      const isProminent = !isNeutral && (v.in_interface || v.magnitude >= 2.0)
      const baseRad = isNeutral
        ? v.in_interface ? 3.2 : 2.6
        : isProminent
          ? Math.min(9.5, 4.4 + Math.sqrt(Math.max(v.magnitude, 0)) * 1.4)
          : 3.3
      const rad = isHighlight ? baseRad + 2.4 : baseRad

      const fill =
        viewMode === 'pae_domains' && !v.in_interface && v.magnitude < 2.0 && v.dom_id
          ? DOM_COLORS[v.dom_id % DOM_COLORS.length]
          : dirCol

      if (isHighlight) {
        ctx.beginPath()
        ctx.arc(px, py, rad + 5.5, 0, Math.PI * 2)
        ctx.strokeStyle = '#fbbf24'
        ctx.lineWidth = 1.8
        ctx.setLineDash([3, 2])
        ctx.stroke()
        ctx.setLineDash([])
      }

      ctx.beginPath()
      ctx.arc(px, py, rad, 0, Math.PI * 2)
      ctx.fillStyle = fill
      ctx.globalAlpha = isHighlight
        ? 0.98
        : isNeutral
          ? v.in_interface ? 0.52 : 0.30
          : v.in_interface
            ? 0.96
            : v.magnitude >= 2.0
              ? 0.92
              : 0.45
      ctx.fill()
      ctx.globalAlpha = 1.0
      ctx.strokeStyle = isHighlight
        ? '#ffffff'
        : isNeutral
          ? 'rgba(15, 23, 42, 0.65)'
          : v.in_interface
            ? '#ffffff'
            : v.magnitude >= 2.0
              ? '#fbbf24'
              : 'rgba(15, 23, 42, 0.9)'
      ctx.lineWidth = isHighlight ? 2.2 : isNeutral ? 0.75 : v.in_interface ? 1.5 : v.magnitude >= 2.0 ? 1.2 : 0.8
      ctx.stroke()
      projList.push({ x: px, y: py, r: rad + 3, v })
    }
    projectedRef.current = projList

    // Label top 5 driving variants — strictly prioritize active non-neutral drivers!
    const activeVisible = visibleVars.filter((v) => resolveVariantDirection(v, data.is_quant) !== 'neutral')
    const labelCandidatePool = activeVisible.length > 0 ? activeVisible : visibleVars
    const sortedAll = [...labelCandidatePool].sort((a, b) => b.magnitude - a.magnitude)
    const topLabels: ComplexVariant[] = []
    const seenLbl = new Set<string>()
    for (const v of sortedAll) {
      if (topLabels.length >= 2) break
      if (v.magnitude >= 2.0 || v.in_interface) {
        const k = `${v.chain}-${v.aa_change}`
        if (!seenLbl.has(k)) {
          seenLbl.add(k)
          topLabels.push(v)
        }
      }
    }
    for (const v of sortedAll.filter((x) => x.in_interface)) {
      if (topLabels.length >= 5) break
      const k = `${v.chain}-${v.aa_change}`
      if (!seenLbl.has(k)) {
        seenLbl.add(k)
        topLabels.push(v)
      }
    }
    if (topLabels.length === 0) {
      for (const v of sortedAll.slice(0, 3)) {
        const k = `${v.chain}-${v.aa_change}`
        if (!seenLbl.has(k)) {
          seenLbl.add(k)
          topLabels.push(v)
        }
      }
    }

    ctx.font = '600 10.5px "JetBrains Mono", monospace'
    interface PillBox {
      v: ComplexVariant
      ax: number
      ay: number
      x: number
      y: number
      w: number
      h: number
      label: string
      col: string
    }
    const pills: PillBox[] = topLabels.map((v) => {
      const [px, py] = proj(v.coord)
      const dir = resolveVariantDirection(v, data.is_quant)
      const col = directionColorHex(dir)
      const statTxt = formatVariantPill(v, data.is_quant)
      const chTag = data.kind === 'coupled_ppi' ? `[${v.chain === 'A' ? data.gene1 : data.gene2}] ` : ''
      const label = `${chTag}${v.aa_change} · ${statTxt}`
      const w = Math.min(ctx.measureText(label).width + 18, Math.max(100, W - 20))
      const h = 19
      const lx = Math.max(10, Math.min(Math.max(10, W - w - 10), px + w + 16 > W ? px - w - 12 : px + 12))
      const ly = Math.max(60, Math.min(Math.max(60, H - h - 36), py - 12))
      return { v, ax: px, ay: py, x: lx, y: ly, w, h, label, col }
    })

    // 20-pass de-overlap repulsion solver
    for (let pass = 0; pass < 20; pass++) {
      for (let i = 0; i < pills.length; i++) {
        for (let j = i + 1; j < pills.length; j++) {
          const a = pills[i], b = pills[j]
          const ox = Math.min(a.x + a.w + 6, b.x + b.w + 6) - Math.max(a.x, b.x)
          const oy = Math.min(a.y + a.h + 5, b.y + b.h + 5) - Math.max(a.y, b.y)
          if (ox > 0 && oy > 0) {
            const dy = oy * 0.55
            if (a.y <= b.y) { a.y -= dy; b.y += dy } else { a.y += dy; b.y -= dy }
          }
        }
        pills[i].x = Math.max(10, Math.min(Math.max(10, W - pills[i].w - 10), pills[i].x))
        pills[i].y = Math.max(60, Math.min(Math.max(60, H - pills[i].h - 36), pills[i].y))
      }
    }

    for (const p of pills) {
      const tx = Math.max(p.x, Math.min(p.x + p.w, p.ax))
      const ty = Math.max(p.y, Math.min(p.y + p.h, p.ay))
      ctx.strokeStyle = p.col
      ctx.lineWidth = 0.95
      ctx.beginPath()
      ctx.moveTo(p.ax, p.ay)
      ctx.lineTo(tx, ty)
      ctx.stroke()

      ctx.fillStyle = 'rgba(6, 9, 19, 0.93)'
      ctx.strokeStyle = p.col
      ctx.lineWidth = 1.1
      ctx.beginPath()
      ctx.roundRect(p.x, p.y, p.w, p.h, 5)
      ctx.fill()
      ctx.stroke()

      ctx.fillStyle = p.col
      ctx.beginPath()
      ctx.arc(p.x + 7, p.y + p.h / 2, 3, 0, Math.PI * 2)
      ctx.fill()

      ctx.fillStyle = '#f8fafc'
      ctx.fillText(p.label, p.x + 14, p.y + 13)
    }

    // Legend pill top-left
    ctx.fillStyle = 'rgba(6, 9, 19, 0.88)'
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.25)'
    ctx.beginPath()
    ctx.roundRect(10, 10, 295, 44, 8)
    ctx.fill()
    ctx.stroke()
    ctx.font = '700 11px "JetBrains Mono", monospace'
    ctx.fillStyle = '#38bdf8'
    ctx.fillText(`Chain A: ${data.gene1}`, 20, 27)
    ctx.fillStyle = data.chain_b_type === 'dna' || data.chain_b_type === 'rna' ? '#34d399' : data.chain_b_type === 'homomer' ? '#fbbf24' : '#e879f9'
    ctx.fillText(
      data.chain_b_coords.length === 0
        ? `Target: ${data.chain_b_label}`
        : showPartner
          ? `Partner: ${data.chain_b_label}`
          : `Partner Hidden (Monomer View)`,
      20,
      44,
    )

    // Direction color key bottom-right
    const keyW = data.is_quant ? 236 : 300
    const keyX = W - keyW - 10
    const keyY = H - 30
    ctx.fillStyle = 'rgba(6, 9, 19, 0.88)'
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.25)'
    ctx.beginPath()
    ctx.roundRect(keyX, keyY, keyW, 22, 6)
    ctx.fill()
    ctx.stroke()
    ctx.font = '600 9.5px "JetBrains Mono", monospace'
    ctx.fillStyle = '#fb7185'
    ctx.fillText(data.is_quant ? '● Shorter ↓' : '● Risk ↑', keyX + 8, keyY + 14.5)
    ctx.fillStyle = data.is_quant ? '#34d399' : '#38bdf8'
    ctx.fillText(data.is_quant ? '● Taller ↑' : '● Protect ↓', keyX + (data.is_quant ? 92 : 76), keyY + 14.5)
    if (!data.is_quant) {
      ctx.fillStyle = '#94a3b8'
      ctx.fillText('● Neutral', keyX + 164, keyY + 14.5)
    }
    ctx.fillStyle = '#e2e8f0'
    ctx.fillText('○ Iface', keyX + (data.is_quant ? 174 : 238), keyY + 14.5)

    ctx.restore()
  }, [data, rot, viewMode, showPartner, showBridges, bounds, ifaceSetA, ifaceSetB, highlightedKey, hovered])

  // Render real AlphaFold v6 PAE Heatmap when available
  useEffect(() => {
    const cvs = paeRef.current
    const hm = data.pae_heatmap
    if (!cvs || !hm || !hm.values || !hm.values.length) return
    const ctx = cvs.getContext('2d')
    if (!ctx) return
    const N = hm.size
    const W = 210
    cvs.width = W
    cvs.height = W
    const cell = W / N
    for (let r = 0; r < N; r++) {
      for (let c = 0; c < N; c++) {
        const val = hm.values[r][c]
        const f = Math.max(0, Math.min(1, 1 - val / 30))
        const R = Math.round(7 + f * f * 45)
        const G = Math.round(11 + f * 200)
        const B = Math.round(21 + f * 135)
        ctx.fillStyle = `rgb(${R},${G},${B})`
        ctx.fillRect(c * cell, r * cell, Math.ceil(cell), Math.ceil(cell))
      }
    }
    if (hm.variant_bins) {
      for (const vb of hm.variant_bins) {
        const pos = (vb.bin + 0.5) * cell
        ctx.fillStyle = vb.is_iface ? '#facc15' : '#f43f5e'
        ctx.beginPath()
        ctx.arc(pos, pos, vb.is_iface ? 3.5 : 2.2, 0, Math.PI * 2)
        ctx.fill()
      }
    }
  }, [data.pae_heatmap])

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect()
    const mx = e.clientX - rect.left
    const my = e.clientY - rect.top
    if (dragRef.current.active) {
      const dx = e.clientX - dragRef.current.x
      const dy = e.clientY - dragRef.current.y
      dragRef.current.x = e.clientX
      dragRef.current.y = e.clientY
      setRot((r) => ({ yaw: r.yaw + dx * 0.01, pitch: Math.max(-1.4, Math.min(1.4, r.pitch + dy * 0.01)) }))
      return
    }
    let found: ComplexVariant | null = null
    let bestD = 14
    for (const p of projectedRef.current) {
      const d = Math.hypot(mx - p.x, my - p.y)
      if (d < Math.max(p.r, 8) && d < bestD) {
        bestD = d
        found = p.v
      }
    }
    setHovered(found)
  }

  return (
    <div className="rounded-2xl border border-slate-800 bg-[#080d1a] overflow-hidden shadow-2xl">
      {/* Control Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-3 border-b border-slate-800 bg-slate-950/70">
        <div className="flex flex-wrap items-center gap-1.5">
          {([
            ['chains', 'Complex Chains'],
            ['interface', 'Interface Contacts'],
            ['pae_domains', 'PAE Rigid Domains'],
          ] as [ViewMode, string][]).map(([m, lbl]) => (
            <button
              key={m}
              type="button"
              onClick={() => setViewMode(m)}
              className={`px-2.5 py-1 rounded-lg text-xs font-mono font-semibold transition ${
                viewMode === m
                  ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-400/50'
                  : 'bg-slate-900 text-slate-400 border border-slate-800 hover:text-slate-200'
              }`}
            >
              {lbl}
            </button>
          ))}
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {data.chain_b_coords.length > 0 && (
            <button
              type="button"
              onClick={() => setShowPartner((s) => !s)}
              className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-xs font-mono font-semibold border transition ${
                showPartner
                  ? 'bg-fuchsia-500/15 text-fuchsia-300 border-fuchsia-400/40'
                  : 'bg-amber-500/15 text-amber-300 border-amber-400/40'
              }`}
              title="Toggle binding partner / DNA helix to compare monomer vs biological assembly"
            >
              {showPartner ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
              {showPartner ? 'Multimer ON' : 'Monomer Only'}
            </button>
          )}
          {data.contact_bridges.length > 0 && (
            <button
              type="button"
              onClick={() => setShowBridges((s) => !s)}
              className={`inline-flex items-center gap-1 px-2 py-1 rounded-lg text-xs font-mono border ${
                showBridges ? 'bg-amber-500/15 text-amber-300 border-amber-400/40' : 'bg-slate-900 text-slate-500 border-slate-800'
              }`}
            >
              <Layers className="w-3.5 h-3.5" /> Bridges
            </button>
          )}
          <button
            type="button"
            onClick={() => setAutoSpin((s) => !s)}
            className="inline-flex items-center gap-1 px-2 py-1 rounded-lg text-xs font-mono bg-slate-900 text-slate-300 border border-slate-800 hover:border-slate-600"
          >
            {autoSpin ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
          </button>
          <button
            type="button"
            onClick={() => setRot({ yaw: 0.45, pitch: 0.24 })}
            className="inline-flex items-center gap-1 px-2 py-1 rounded-lg text-xs font-mono bg-slate-900 text-slate-300 border border-slate-800 hover:border-slate-600"
            title="Reset camera"
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Main 3D Stage + Real PAE Matrix Sidebar */}
      <div className="grid grid-cols-1 lg:grid-cols-12">
        <div className={`${data.pae_heatmap ? 'lg:col-span-8' : 'lg:col-span-12'} relative`}>
          <canvas
            ref={canvasRef}
            className="w-full h-[430px] cursor-grab active:cursor-grabbing block"
            onMouseDown={(e) => { dragRef.current = { active: true, x: e.clientX, y: e.clientY } }}
            onMouseUp={() => { dragRef.current.active = false }}
            onMouseLeave={() => { dragRef.current.active = false; setHovered(null) }}
            onMouseMove={handleMouseMove}
          />
          {hovered && (() => {
            const hDir = resolveVariantDirection(hovered, data.is_quant)
            const hCol = directionColorHex(hDir)
            const hClin = formatVariantClinical(hovered, data.is_quant)
            return (
              <div className="absolute bottom-3 left-3 max-w-sm rounded-xl border border-cyan-500/40 bg-slate-950/95 px-3 py-2.5 text-xs font-mono shadow-xl pointer-events-none">
                <div className="flex items-center justify-between gap-3">
                  <span className="font-bold text-cyan-300">
                    {hovered.chain === 'A' ? data.gene1 : data.gene2} · {hovered.aa_change}
                  </span>
                  <div className="flex items-center gap-1.5">
                    <span
                      className="rounded px-1.5 py-0.5 text-[10px] font-bold"
                      style={{ color: hCol, backgroundColor: `${hCol}22` }}
                    >
                      {directionLabel(hDir)}
                    </span>
                    <span className={hovered.in_interface ? 'text-emerald-300 text-[10px]' : 'text-slate-400 text-[10px]'}>
                      {hovered.in_interface ? '● INTERFACE' : 'Domain'}
                    </span>
                  </div>
                </div>
                <div className="mt-1.5 text-slate-100 font-bold">
                  {hClin.primary}
                  {hClin.detail && (
                    <span className="ml-1.5 font-normal text-[11px] text-slate-300">
                      · {hClin.detail}
                    </span>
                  )}
                </div>
                {!data.is_quant && hClin.bayesDetail && (
                  <div className="mt-0.5 text-[10.5px] text-slate-400">
                    {hClin.bayesDetail}
                  </div>
                )}
                <div className="mt-1 text-slate-400 flex flex-wrap gap-x-3 gap-y-0.5 text-[11px]">
                  {hovered.am != null && <span>AM={hovered.am.toFixed(2)}</span>}
                  {hovered.ddg != null && <span>ΔΔG={hovered.ddg >= 0 ? '+' : ''}{hovered.ddg.toFixed(1)}</span>}
                  {hovered.esm1b != null && <span>ESM-1b={hovered.esm1b.toFixed(1)}</span>}
                  {hovered.dist_partner_A != null && <span>d_partner={hovered.dist_partner_A.toFixed(1)}Å</span>}
                </div>
              </div>
            )
          })()}
        </div>

        {data.pae_heatmap && (
          <div className="lg:col-span-4 border-t lg:border-t-0 lg:border-l border-slate-800 bg-[#060a17] p-4 flex flex-col justify-between">
            <div>
              <div className="text-[11px] font-mono font-bold uppercase tracking-wider text-emerald-400">
                Real AlphaFold v6 PAE Matrix
              </div>
              <div className="text-xs text-slate-400 mt-0.5">
                {data.gene1} ({data.pae_heatmap.L} aa) · {data.metrics.n_rigid_domains || 1} rigid domain(s)
              </div>
              <div className="mt-3 flex justify-center">
                <canvas ref={paeRef} className="rounded-lg border border-slate-700 w-[210px] h-[210px]" />
              </div>
              <div className="mt-2 flex items-center justify-between text-[10px] font-mono text-slate-400 px-1">
                <span className="text-emerald-300">■ 0–5 Å (Rigidly Coupled)</span>
                <span className="text-slate-500">■ 20–30 Å (Uncoupled)</span>
              </div>
              <p className="mt-2 text-[11px] text-slate-400 leading-relaxed">
                Bright emerald off-diagonal blocks show rigidly coupled domains (<span className="text-emerald-300">PAE ≤ 6 Å</span>);
                dark navy regions reveal flexible inter-domain linkers pruned by <span className="text-cyan-300 font-mono">D_PAE = √(d² + PAE²)</span>.
                Gold dots mark driving interface variants.
              </p>
            </div>
            <div className="mt-3 pt-2 border-t border-slate-800 text-[11px] font-mono text-slate-400 flex items-center justify-between">
              <span>Structure: {data.pdb_id || data.pdb_source}</span>
              {data.pDockQ != null && <span className="text-fuchsia-300">pDockQ={data.pDockQ.toFixed(2)}</span>}
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
