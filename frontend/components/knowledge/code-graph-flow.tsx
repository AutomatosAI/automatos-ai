/**
 * The CodeGraph drawing's data: the call graph and the architecture analysis in, ReactFlow's nodes and edges out.
 * Pure, so what a view, a type or a file choice draws can be tested without the canvas.
 */
import type { ReactNode } from 'react'
import { MarkerType, type Edge, type Node } from 'reactflow'

export interface CallGraphNode {
  readonly id: string
  /** The qualified name, which the edges are written in. */
  readonly symbol: string
  readonly name: string
  readonly type: string
  readonly file: string
  readonly line?: number | null
  /** Steps from the symbol that was asked for, which is 0. */
  readonly level: number
}

export interface CallGraphEdge {
  readonly from: string
  readonly to: string
  readonly type: string
}

export interface CallGraph {
  /** The symbol as it was asked for, which may be a short name. */
  readonly root_symbol: string
  readonly direction: string
  readonly nodes: readonly CallGraphNode[]
  readonly edges: readonly CallGraphEdge[]
}

export interface ArchitectureData {
  communities: Array<{
    cluster_id: number
    size: number
    files: string[]
    members: Array<{ id: number; name: string; type: string; file: string }>
  }>
  hotspots: Array<{ id: number; name: string; file: string; fan_out: number; betweenness: number }>
  cycles: string[][]
  metrics: Record<string, { mean: number; max: number }>
  modularity_score: number
}

export type ViewMode = 'default' | 'clusters' | 'heatmap'
export type GraphType = 'all' | 'calls' | 'imports' | 'extends'

/** What a drawn node carries for the file tree and the Symbol Details panel. */
export interface SymbolData {
  readonly label: ReactNode
  readonly name: string
  readonly file: string
  readonly line?: number | null
}

export interface IndexedFile {
  readonly file_path: string
  readonly symbol_count: number
}

export const nodeColors = {
  function: '#e8590c',   // brand orange
  class: '#d97706',      // amber
  method: '#c2410c',     // deep orange
  import: '#b45309',     // warm brown
  interface: '#ea580c',  // bright orange
}

export const clusterColors = [
  '#e8590c', '#d97706', '#c2410c', '#dc2626', '#ea580c',
  '#b45309', '#f59e0b', '#f97316', '#ef4444', '#ca8a04',
  '#a16207', '#e11d48', '#fb923c', '#fbbf24', '#78350f',
]

/** The heatmap's colour for a symbol whose links out were not read. */
export const UNMEASURED_COLOR = '#64748b'

const EDGE_COLORS: Record<string, string> = { calls: '#e8590c', extends: '#d97706' }
const OTHER_EDGE_COLOR = '#f59e0b'
const CYCLE_COLOR = '#ef4444'

// Heatmap: green (low risk) → yellow → red (high risk)
export function heatmapColor(value: number, max: number): string {
  const ratio = max > 0 ? Math.min(value / max, 1) : 0
  if (ratio < 0.33) return `rgb(${Math.round(ratio * 3 * 255)}, 200, 80)`
  if (ratio < 0.66) return `rgb(255, ${Math.round((1 - (ratio - 0.33) * 3) * 200)}, 60)`
  return `rgb(255, ${Math.round((1 - ratio) * 100)}, 60)`
}

/** The files the analysis names, with the symbols it lists of each. */
export function indexedFiles(arch: ArchitectureData | undefined): IndexedFile[] {
  const counts = new Map<string, number>()
  for (const { file } of (arch?.communities ?? []).flatMap((community) => community.members ?? [])) {
    if (file) counts.set(file, (counts.get(file) ?? 0) + 1)
  }
  return Array.from(counts, ([file_path, symbol_count]) => ({ file_path, symbol_count }))
    .sort((a, b) => a.file_path.localeCompare(b.file_path))
}

/** What the analysis knows of a symbol, by its id: two symbols may share a name. */
interface ArchitectureIndex {
  readonly clusterOf: ReadonlyMap<string, number>
  readonly hotspotFanOut: ReadonlyMap<string, number>
  readonly cycleSteps: ReadonlySet<string>
  readonly maxFanOut: number
}

function architectureIndex(arch: ArchitectureData | undefined): ArchitectureIndex {
  const members = (arch?.communities ?? []).flatMap((community) =>
    (community.members ?? []).map((member) => [String(member.id), community.cluster_id] as const))
  const steps = (arch?.cycles ?? []).flatMap((cycle) =>
    cycle.map((from, i) => `${from}->${cycle[(i + 1) % cycle.length]}`))
  return {
    clusterOf: new Map(members),
    hotspotFanOut: new Map((arch?.hotspots ?? []).map((hotspot) => [String(hotspot.id), hotspot.fan_out])),
    cycleSteps: new Set(steps),
    maxFanOut: arch?.metrics?.fan_out?.max || 1,
  }
}

const stepOf = (edge: CallGraphEdge) => `${edge.from}->${edge.to}`

/**
 * The edges once each. The one asked for by a short name is written with that name in its own edges, and the drawing
 * knows it by its qualified name.
 */
function edgesOf(graph: CallGraph, rootSymbol: string): CallGraphEdge[] {
  const qualified = (symbol: string) => (symbol === graph.root_symbol ? rootSymbol : symbol)
  const edges = graph.edges.map((edge) => ({ ...edge, from: qualified(edge.from), to: qualified(edge.to) }))
  return Array.from(new Map(edges.map((edge) => [`${stepOf(edge)}:${edge.type}`, edge])).values())
}

/** How many symbols each one leads to. An incoming graph holds only the links into the symbol, so it cannot say. */
function fanOutIn(graph: CallGraph, edges: readonly CallGraphEdge[]): (symbol: string) => number | undefined {
  if (graph.direction === 'incoming') return () => undefined
  const targets = new Map<string, Set<string>>()
  for (const edge of edges) targets.set(edge.from, (targets.get(edge.from) ?? new Set<string>()).add(edge.to))
  return (symbol) => targets.get(symbol)?.size ?? 0
}

/** Each symbol once: one that leads back to the symbol asked for by a short name lists that symbol a second time. */
function nodesOf(graph: CallGraph): CallGraphNode[] {
  const seen = new Set<string>()
  return graph.nodes.filter((node) => !seen.has(node.symbol) && seen.add(node.symbol))
}

interface NodeLook {
  readonly background: string
  readonly border: string
  readonly cluster: number | undefined
  readonly isHotspot: boolean
}

function drawnNode(node: CallGraphNode, index: number, look: NodeLook): Node<SymbolData> {
  const isRoot = node.level === 0
  return {
    id: node.symbol,
    type: 'default',
    data: {
      name: node.name,
      file: node.file,
      line: node.line,
      label: (
        <div className="text-center">
          {look.isHotspot && <span title="Hotspot">⚠️ </span>}
          {node.name}
          {look.cluster !== undefined && <div className="text-[10px] opacity-70">Cluster {look.cluster}</div>}
        </div>
      ),
    },
    position: {
      x: isRoot ? 400 : (index % 3) * 300 + 100,
      y: isRoot ? 300 : Math.floor(index / 3) * 150 + 50,
    },
    style: {
      background: look.background,
      color: 'white',
      border: look.border,
      borderRadius: '8px',
      padding: '12px',
      minWidth: '150px',
      fontSize: '12px',
    },
  }
}

function drawnEdge(edge: CallGraphEdge, isCycle: boolean): Edge {
  const color = isCycle ? CYCLE_COLOR : EDGE_COLORS[edge.type] ?? OTHER_EDGE_COLOR
  return {
    id: `${stepOf(edge)}:${edge.type}`,
    source: edge.from,
    target: edge.to,
    type: 'smoothstep',
    animated: isCycle || edge.type === 'calls',
    label: isCycle ? `${edge.type} (cycle)` : edge.type,
    style: { stroke: color, strokeWidth: isCycle ? 3 : 2 },
    markerEnd: { type: MarkerType.ArrowClosed, color },
  }
}

function borderOf(isRoot: boolean, isHotspot: boolean): string {
  if (isRoot) return '3px solid #fff'
  return isHotspot ? '2px dashed #fbbf24' : '1px solid rgba(255,255,255,0.15)'
}

export interface Flow {
  readonly nodes: Node<SymbolData>[]
  readonly edges: Edge[]
}

/** The drawing of one call graph, coloured for the view, with only the links of the type chosen and what they join. */
export function flowOf(graph: CallGraph, arch: ArchitectureData | undefined, view: ViewMode, type: GraphType): Flow {
  const known = architectureIndex(arch)
  const rootSymbol = graph.nodes.find((node) => node.level === 0)?.symbol ?? graph.root_symbol
  const everyEdge = edgesOf(graph, rootSymbol)
  const fanOut = fanOutIn(graph, everyEdge)
  const edges = type === 'all' ? everyEdge : everyEdge.filter((edge) => edge.type === type)
  const joined = new Set([rootSymbol, ...edges.flatMap((edge) => [edge.from, edge.to])])

  const colorOf = (node: CallGraphNode, cluster: number | undefined): string => {
    if (cluster !== undefined) return clusterColors[cluster % clusterColors.length]
    if (view === 'heatmap') {
      const links = known.hotspotFanOut.get(node.id) ?? fanOut(node.symbol)
      return links === undefined ? UNMEASURED_COLOR : heatmapColor(links, known.maxFanOut)
    }
    return nodeColors[node.type as keyof typeof nodeColors] ?? nodeColors.function
  }

  const shown = nodesOf(graph).filter((node) => type === 'all' || joined.has(node.symbol))
  const nodes = shown.map((node, index) => {
    const cluster = view === 'clusters' ? known.clusterOf.get(node.id) : undefined
    const isHotspot = known.hotspotFanOut.has(node.id)
    const border = borderOf(node.level === 0, isHotspot)
    return drawnNode(node, index, { background: colorOf(node, cluster), border, cluster, isHotspot })
  })
  return { nodes, edges: edges.map((edge) => drawnEdge(edge, known.cycleSteps.has(stepOf(edge)))) }
}

/** The same nodes, with those of `file` glowing. */
export function withFileHighlighted(nodes: Node<SymbolData>[], file: string | null): Node<SymbolData>[] {
  if (file === null) return nodes
  return nodes.map((node) =>
    node.data.file === file ? { ...node, style: { ...node.style, boxShadow: '0 0 12px rgba(232, 89, 12, 0.8)' } } : node)
}
