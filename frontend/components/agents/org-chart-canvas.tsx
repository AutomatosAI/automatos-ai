'use client'

import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import ReactFlow, {
  Background,
  Controls,
  MiniMap,
  useNodesState,
  useEdgesState,
  MarkerType,
  type Node,
  type Edge,
  type ReactFlowInstance,
} from 'reactflow'
import 'reactflow/dist/style.css'
import { OrgChartNode, type OrgChartNodeData } from './org-chart-node'
import { NODE_HEIGHT, NODE_WIDTH, openingViewport } from './org-chart-view'

// ── Types ─────────────────────────────────────────────────────

export interface OrgChartAgent {
  id: number
  name: string
  job_title: string | null
  team: string | null
  status: string
  model: string | null
  skills: string[]
  tools_count: number
  reports_to_id: number | null
  direct_reports_count: number
  is_system_agent?: boolean
}

interface OrgChartCanvasProps {
  agents: OrgChartAgent[]
  edges: Array<{ from: number; to: number }>
  className?: string
}

const nodeTypes = { orgAgent: OrgChartNode }

// ── Constants ────────────────────────────────────────────────

const GAP_X = 40
const GAP_Y = 60
const LINE_COLOUR = 'hsl(var(--muted-foreground) / 0.6)'

/** PRD-315 2.8: the zoom buttons and the small map in the theme's colours, in both tones. */
const CONTROLS_CLASS = [
  'overflow-hidden rounded-lg border border-border',
  '[&>button]:!border-border [&>button]:!bg-card [&>button]:!fill-foreground',
  '[&>button:hover]:!bg-secondary',
].join(' ')
const MAP_CLASS = 'overflow-hidden rounded-lg border border-border !bg-card'
const MAP_MASK = 'hsl(var(--muted) / 0.7)'

function mapColour(node: Node<OrgChartNodeData>): string {
  if (node.data.isSystemAgent) return 'hsl(var(--primary))'
  if (node.data.status === 'active') return 'hsl(var(--success))'
  return 'hsl(var(--muted-foreground))'
}

// ── Hierarchical tree layout ────────────────────────────────

interface TreeNode {
  agent: OrgChartAgent
  children: TreeNode[]
}

function buildTree(agents: OrgChartAgent[], edgeList: Array<{ from: number; to: number }>): TreeNode[] {
  const agentMap = new Map(agents.map(a => [a.id, a]))
  const childrenMap = new Map<number, number[]>()

  for (const e of edgeList) {
    const children = childrenMap.get(e.from) ?? []
    children.push(e.to)
    childrenMap.set(e.from, children)
  }

  const childIds = new Set(edgeList.map(e => e.to))
  const rootIds = agents
    .filter(a => !childIds.has(a.id))
    .map(a => a.id)

  function buildSubtree(id: number): TreeNode | null {
    const agent = agentMap.get(id)
    if (!agent) return null
    const kids = (childrenMap.get(id) ?? [])
      .map(buildSubtree)
      .filter((n): n is TreeNode => n !== null)
    // Sort children by team then name for consistent layout
    kids.sort((a, b) => {
      const teamA = a.agent.team ?? ''
      const teamB = b.agent.team ?? ''
      if (teamA !== teamB) return teamA.localeCompare(teamB)
      return a.agent.name.localeCompare(b.agent.name)
    })
    return { agent, children: kids }
  }

  return rootIds
    .map(buildSubtree)
    .filter((n): n is TreeNode => n !== null)
}

function layoutTree(roots: TreeNode[]): { nodes: Node<OrgChartNodeData>[]; edges: Edge[] } {
  const nodes: Node<OrgChartNodeData>[] = []
  const edges: Edge[] = []

  // First pass: compute subtree widths
  function subtreeWidth(node: TreeNode): number {
    if (node.children.length === 0) return NODE_WIDTH
    const childrenWidth = node.children.reduce(
      (sum, child) => sum + subtreeWidth(child) + GAP_X,
      -GAP_X,
    )
    return Math.max(NODE_WIDTH, childrenWidth)
  }

  // Second pass: position nodes
  function positionNode(node: TreeNode, x: number, y: number, parentId?: number): void {
    const nodeId = String(node.agent.id)

    nodes.push({
      id: nodeId,
      type: 'orgAgent',
      position: { x, y },
      data: {
        id: node.agent.id,
        name: node.agent.name,
        jobTitle: node.agent.job_title,
        team: node.agent.team,
        status: node.agent.status,
        model: node.agent.model,
        skills: node.agent.skills,
        toolsCount: node.agent.tools_count,
        directReportsCount: node.agent.direct_reports_count,
        isSystemAgent: node.agent.is_system_agent ?? false,
      },
    })

    if (parentId !== undefined) {
      edges.push({
        id: `e-${parentId}-${node.agent.id}`,
        source: String(parentId),
        target: nodeId,
        type: 'smoothstep',
        animated: false,
        style: {
          stroke: LINE_COLOUR,
          strokeWidth: 1.5,
        },
        markerEnd: {
          type: MarkerType.ArrowClosed,
          color: LINE_COLOUR,
          width: 12,
          height: 12,
        },
      })
    }

    if (node.children.length === 0) return

    const totalWidth = subtreeWidth(node)
    let childX = x + NODE_WIDTH / 2 - totalWidth / 2
    const childY = y + NODE_HEIGHT + GAP_Y

    for (const child of node.children) {
      const childWidth = subtreeWidth(child)
      const childCenterX = childX + childWidth / 2 - NODE_WIDTH / 2
      positionNode(child, childCenterX, childY, node.agent.id)
      childX += childWidth + GAP_X
    }
  }

  // Position all root trees side by side
  let rootX = 0
  for (const root of roots) {
    const width = subtreeWidth(root)
    const centerX = rootX + width / 2 - NODE_WIDTH / 2
    positionNode(root, centerX, 0)
    rootX += width + GAP_X * 2
  }

  return { nodes, edges }
}

// ── Component ───────────────────────────────────────────────

/** Where the chart opens, and again when the team filter draws another chart; a person's own zoom is left alone. */
function useOpeningView(nodes: Node<OrgChartNodeData>[], edges: Edge[]) {
  const frame = useRef<HTMLDivElement>(null)
  const [chart, setChart] = useState<ReactFlowInstance | null>(null)

  useEffect(() => {
    const box = frame.current
    if (!chart || !box) return
    chart.setViewport(openingViewport(nodes, edges, { width: box.clientWidth, height: box.clientHeight }))
  }, [chart, nodes, edges])

  // Tab moves from agent to agent: bring the one it lands on into view.
  const showFocused = useCallback((event: React.FocusEvent<HTMLDivElement>) => {
    const card = event.target.closest<HTMLElement>('.react-flow__node')
    const node = chart?.getNode(card?.dataset.id ?? '')
    if (!chart || !node || !event.target.matches(':focus-visible')) return
    const { x, y } = node.position
    chart.setCenter(x + NODE_WIDTH / 2, y + NODE_HEIGHT / 2, { zoom: chart.getZoom() })
  }, [chart])

  return { frame, setChart, showFocused }
}

/** The browser scrolls a clipped box to a focused card; the chart moves by its own view, so undo that scroll. */
function undoScroll(event: React.UIEvent<HTMLDivElement>) {
  event.currentTarget.scrollTo(0, 0)
}

export function OrgChartCanvas({ agents, edges: edgeList, className }: OrgChartCanvasProps) {
  const { layoutedNodes, layoutedEdges } = useMemo(() => {
    const trees = buildTree(agents, edgeList)
    const { nodes: ln, edges: le } = layoutTree(trees)
    return { layoutedNodes: ln, layoutedEdges: le }
  }, [agents, edgeList])

  const [nodes, setNodes, onNodesChange] = useNodesState(layoutedNodes)
  const [flowEdges, setEdges, onEdgesChange] = useEdgesState(layoutedEdges)
  const { frame, setChart, showFocused } = useOpeningView(layoutedNodes, layoutedEdges)

  useEffect(() => {
    setNodes(layoutedNodes)
  }, [layoutedNodes, setNodes])

  useEffect(() => {
    setEdges(layoutedEdges)
  }, [layoutedEdges, setEdges])

  return (
    <div ref={frame} className={className} onFocus={showFocused}>
      {/* Each card is a link of its own (PRD-315 2.29), so the box around it is not a tab stop too. */}
      <ReactFlow
        nodes={nodes}
        edges={flowEdges}
        nodeTypes={nodeTypes}
        onNodesChange={onNodesChange}
        onEdgesChange={onEdgesChange}
        onInit={setChart}
        onScroll={undoScroll}
        nodesFocusable={false}
        edgesFocusable={false}
        minZoom={0.2}
        maxZoom={1.5}
        proOptions={{ hideAttribution: true }}
      >
        <Background gap={20} size={1} color="hsl(var(--border))" />
        <Controls showInteractive={false} className={CONTROLS_CLASS} />
        <MiniMap nodeColor={mapColour} maskColor={MAP_MASK} className={MAP_CLASS} />
      </ReactFlow>
    </div>
  )
}
