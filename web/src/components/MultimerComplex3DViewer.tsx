import React, { useEffect, useMemo, useRef, useState } from 'react'
import { Eye, EyeOff, Layers, Play, Pause, RotateCcw } from 'lucide-react'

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
  z?: number | null
  y?: number | null
  c?: number | null
  magnitude: number
  direction: number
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
    log10_BF_quat_cond?: number
    log10_BF_quat_beyond_mono?: number
    log10_BF_quat_unified?: number
    log10_BF_ppi_cond_m7?: number
    log10_BF_ppi_beyond_mono?: number
    delta_synergy_log10BF?: number
    z_chain1?: number
    z_chain2?: number
    dominant_channel?: string
    top_iface_lovo?: number | null
    n_rigid_domains?: number
    pae_source?: string
  }
  // Chain A backbone (primary protein)
  chain_a_coords: [number, number, number][]
  chain_a_res: number[]
  chain_a_dom: number[]
  chain_a_iface_res: number[]
  // Chain B / Partner / Homomer subunit / DNA-RNA backbone
  chain_b_label: string
  chain_b_type: 'protein' | 'homomer' | 'dna' | 'rna' | 'none'
  chain_b_coords: [number, number, number][]
  chain_b_res: number[]
  chain_b_iface_res: number[]
  // Interface contact bridges (pairs of 3D endpoints [xyzA, xyzB])
  contact_bridges: [[number, number, number], [number, number, number]][]
  // Rare exome variants on Chain A and (for coupled PPI) Chain B
  variants: ComplexVariant[]
  // Optional compact real AlphaFold v6 PAE matrix (e.g. 64x64 uint8 values in Angstroms)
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

export const MultimerComplex3DViewer: React.FC<{ data: MultimerComplex3DData }> = ({ data }) => {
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
    const scalePx = (Math.min(W, H) * 0.42) / Math.max(bounds.scale, 1)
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

    // Draw backbone segments helper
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

    // Draw Chain B first (if toggled on), then bridges, then Chain A, then depth-sorted variants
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

    // Depth-sorted variants
    const visibleVars = (data.variants || []).filter((v) => showPartner || v.chain === 'A')
    const mappedV = visibleVars.map((v) => {
      const [px, py, pz] = proj(v.coord)
      return { v, px, py, pz }
    })
    mappedV.sort((a, b) => a.pz - b.pz)

    const projList: { x: number; y: number; r: number; v: ComplexVariant }[] = []
    for (const item of mappedV) {
      const { v, px, py } = item
      const isTop = v.in_interface && v.magnitude >= 1.2
      const rad = v.in_interface ? Math.min(9.5, 4.5 + Math.sqrt(Math.max(v.magnitude, 0)) * 1.4) : 3.2
      let fill = '#94a3b8'
      if (v.in_interface) {
        if (v.chain === 'B') {
          fill = '#e879f9'
        } else if (data.is_quant) {
          fill = v.direction >= 0 ? '#34d399' : '#fb7185'
        } else {
          fill = v.direction >= 0 ? '#f97316' : '#38bdf8'
        }
      } else if (viewMode === 'pae_domains' && v.dom_id) {
        fill = DOM_COLORS[v.dom_id % DOM_COLORS.length]
      }
      ctx.beginPath()
      ctx.arc(px, py, rad, 0, Math.PI * 2)
      ctx.fillStyle = fill
      ctx.globalAlpha = v.in_interface ? 0.96 : 0.48
      ctx.fill()
      ctx.globalAlpha = 1.0
      ctx.strokeStyle = isTop ? '#ffffff' : 'rgba(15, 23, 42, 0.9)'
      ctx.lineWidth = isTop ? 1.5 : 0.8
      ctx.stroke()
      projList.push({ x: px, y: py, r: rad + 3, v })
    }
    projectedRef.current = projList

    // Label top 5 driving interface variants cleanly (both Chain A and Chain B if present)
    const topLabels = [...visibleVars]
      .filter((v) => v.in_interface)
      .sort((a, b) => b.magnitude - a.magnitude)
      .slice(0, 5)
    ctx.font = '600 10.5px "JetBrains Mono", monospace'
    const placedBoxes: [number, number, number, number][] = []
    for (const v of topLabels) {
      const [px, py] = proj(v.coord)
      const statTxt = data.is_quant && v.beta != null
        ? `${v.beta >= 0 ? '+' : ''}${v.beta.toFixed(2)}SD`
        : v.y != null && v.c != null
        ? `${v.y}:${v.c}`
        : ''
      const chTag = data.kind === 'coupled_ppi' ? `[${v.chain === 'A' ? data.gene1 : data.gene2}] ` : ''
      const label = `${chTag}${v.aa_change}${statTxt ? ` (${statTxt})` : ''}`
      const tw = ctx.measureText(label).width + 10
      const th = 17
      let lx = px + 10
      let ly = py - 12
      if (lx + tw > W - 8) lx = px - tw - 10
      if (ly < 8) ly = py + 12
      for (const [bx, by, bw, bh] of placedBoxes) {
        if (lx < bx + bw && lx + tw > bx && ly < by + bh && ly + th > by) {
          ly = by + bh + 4
        }
      }
      placedBoxes.push([lx, ly, tw, th])
      ctx.strokeStyle = v.chain === 'B' ? '#e879f9' : '#38bdf8'
      ctx.lineWidth = 0.9
      ctx.beginPath()
      ctx.moveTo(px, py)
      ctx.lineTo(lx + tw * 0.5, ly + th * 0.5)
      ctx.stroke()
      ctx.fillStyle = 'rgba(6, 9, 19, 0.92)'
      ctx.strokeStyle = v.chain === 'B' ? '#e879f9' : '#2dd4bf'
      ctx.lineWidth = 1
      ctx.beginPath()
      ctx.roundRect(lx, ly, tw, th, 4)
      ctx.fill()
      ctx.stroke()
      ctx.fillStyle = '#f8fafc'
      ctx.fillText(label, lx + 5, ly + 12)
    }

    // Legend pill top-left
    ctx.fillStyle = 'rgba(6, 9, 19, 0.86)'
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.25)'
    ctx.beginPath()
    ctx.roundRect(10, 10, 290, 44, 8)
    ctx.fill()
    ctx.stroke()
    ctx.font = '700 11px "JetBrains Mono", monospace'
    ctx.fillStyle = '#38bdf8'
    ctx.fillText(`Chain A: ${data.gene1}`, 20, 27)
    ctx.fillStyle = data.chain_b_type === 'dna' || data.chain_b_type === 'rna' ? '#34d399' : data.chain_b_type === 'homomer' ? '#fbbf24' : '#e879f9'
    ctx.fillText(
      showPartner && data.chain_b_coords.length
        ? `Partner: ${data.chain_b_label}`
        : `Partner Hidden (Monomer View)`,
      20,
      44,
    )

    ctx.restore()
  }, [data, rot, viewMode, showPartner, showBridges, bounds, ifaceSetA, ifaceSetB])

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
        const val = hm.values[r][c] // 0..31 Angstroms (0=rigid dark green/teal, 30=uncoupled dark navy)
        const f = Math.max(0, Math.min(1, 1 - val / 30))
        // Crisp AlphaFold PAE color ramp: dark navy (#070b15) -> teal (#0d9488) -> bright emerald (#34d399)
        const R = Math.round(7 + f * f * 45)
        const G = Math.round(11 + f * 200)
        const B = Math.round(21 + f * 135)
        ctx.fillStyle = `rgb(${R},${G},${B})`
        ctx.fillRect(c * cell, r * cell, Math.ceil(cell), Math.ceil(cell))
      }
    }
    // Plot variant interface bins along diagonal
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
              title="Toggle binding partner / DNA helix to see monomer vs biological assembly!"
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
          {hovered && (
            <div className="absolute bottom-3 left-3 max-w-sm rounded-xl border border-cyan-500/40 bg-slate-950/95 px-3 py-2 text-xs font-mono shadow-xl pointer-events-none">
              <div className="flex items-center justify-between gap-3">
                <span className="font-bold text-cyan-300">
                  {hovered.chain === 'A' ? data.gene1 : data.gene2} · {hovered.aa_change}
                </span>
                <span className={hovered.in_interface ? 'text-emerald-300' : 'text-slate-400'}>
                  {hovered.in_interface ? '● INTERFACE' : 'Non-interface'}
                </span>
              </div>
              <div className="mt-1 text-slate-300 flex flex-wrap gap-x-3 gap-y-0.5">
                {data.is_quant && hovered.beta != null && (
                  <span>β={hovered.beta >= 0 ? '+' : ''}{hovered.beta.toFixed(3)} SD (Z={hovered.z?.toFixed(1)})</span>
                )}
                {!data.is_quant && hovered.y != null && (
                  <span>Cases:Ctrl = {hovered.y}:{hovered.c}</span>
                )}
                {hovered.am != null && <span>AM={hovered.am.toFixed(2)}</span>}
                {hovered.dist_partner_A != null && <span>d_partner={hovered.dist_partner_A.toFixed(1)}Å</span>}
              </div>
            </div>
          )}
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
