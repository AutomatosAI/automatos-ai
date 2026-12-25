'use client'

import { useEffect, useMemo, useRef, useState } from 'react'
import dynamic from 'next/dynamic'
import { cn } from '@/lib/utils'
import type { FieldPattern } from '@/hooks/use-missions-api'
import { fieldGraphSignature, patternsToFieldGraph, type FieldGraphNode } from './mission-field-viz-utils'
import { FieldVizErrorBoundary } from './field-viz-error-boundary'
import { GraphView } from '../graph'
import { MissionFieldInspector } from './mission-field-inspector'

interface MissionFieldVizProps {
  missionId: string
  patterns: FieldPattern[]
  className?: string
}

// react-force-graph is WebGL/canvas + window-bound, so it must never run on
// the server. The 3D build is the primary renderer; the 2D build is the
// graceful fallback when WebGL is unavailable or the 3D renderer throws.
const ForceGraph3D = dynamic(() => import('react-force-graph-3d'), {
  ssr: false,
  loading: () => (
    <div className="w-full h-full flex items-center justify-center text-xs text-muted-foreground">
      Loading field…
    </div>
  ),
}) as any

const ForceGraph2D = dynamic(() => import('react-force-graph-2d'), {
  ssr: false,
  loading: () => (
    <div className="w-full h-full flex items-center justify-center text-xs text-muted-foreground">
      Loading field…
    </div>
  ),
}) as any

const BACKGROUND = '#0a0a12'
const LINK_COLOR = 'rgba(148, 163, 184, 0.25)'
const FIRING_COLOR = '#fbbf24' // amber — a pattern that fired for the trace query

function nodeLabel(node: FieldGraphNode): string {
  if (node.kind === 'pattern') {
    return `${node.label}${node.archived ? ' (archived)' : ''}`
  }
  return node.label
}

export function MissionFieldViz({ missionId, patterns, className }: MissionFieldVizProps) {
  const containerRef = useRef<HTMLDivElement>(null)
  const [size, setSize] = useState({ w: 800, h: 400 })
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [firingIds, setFiringIds] = useState<Set<string>>(new Set())

  useEffect(() => {
    if (!containerRef.current) return
    const el = containerRef.current
    const update = () => setSize({ w: el.clientWidth, h: el.clientHeight || 400 })
    update()
    const ro = new ResizeObserver(update)
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  const signature = fieldGraphSignature(patterns)
  // eslint-disable-next-line react-hooks/exhaustive-deps -- the signature stands for the patterns: their fading strengths alone must not restart the layout
  const graphData = useMemo(() => patternsToFieldGraph(patterns), [signature])

  const selectedPattern = useMemo(() => {
    if (!selectedId || !selectedId.startsWith('pattern:')) return null
    const id = selectedId.slice('pattern:'.length)
    return patterns.find((p) => p.id === id) ?? null
  }, [selectedId, patterns])

  const common = {
    graphData,
    width: size.w,
    height: size.h,
    backgroundColor: BACKGROUND,
    nodeLabel,
    nodeColor: (n: FieldGraphNode) => (firingIds.has(n.id) ? FIRING_COLOR : n.color),
    nodeVal: (n: FieldGraphNode) => n.val,
    nodeOpacity: 0.9,
    linkColor: () => LINK_COLOR,
    linkWidth: 1,
    enableNodeDrag: false,
    onNodeClick: (n: FieldGraphNode) => setSelectedId(n.id),
  }

  const renderer =
    graphData.nodes.length <= 1 ? (
      <div className="w-full h-full flex items-center justify-center text-xs text-muted-foreground">
        No field patterns yet.
      </div>
    ) : (
      <div ref={containerRef} className="w-full h-full min-h-[400px]" style={{ background: BACKGROUND }}>
        <FieldVizErrorBoundary
          fallback={<ForceGraph2D {...common} linkDirectionalParticles={1} linkDirectionalParticleWidth={1.5} />}
        >
          <ForceGraph3D
            {...common}
            showNavInfo={false}
            linkDirectionalParticles={1}
            linkDirectionalParticleWidth={1.5}
          />
        </FieldVizErrorBoundary>
      </div>
    )

  return (
    <GraphView
      className={cn('h-full', className)}
      fillHeight
      bareArea
      sidePanel={
        <MissionFieldInspector
          missionId={missionId}
          selected={selectedPattern}
          onClearSelection={() => setSelectedId(null)}
          onFiringChange={setFiringIds}
        />
      }
    >
      {renderer}
    </GraphView>
  )
}
