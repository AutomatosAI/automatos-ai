'use client'

/**
 * PRD-300, more chart kinds (14 Dec 2026) — `treemap`: one whole as rectangles, each as large as its part, flat (one
 * level), at most twelve: the eleven largest and "Other" past that, every share of the true whole (./chart-folds.ts).
 * No large saturated block: every rectangle is a wash of `chart-1` (an area's wash), "Other" a wash of the quiet ink,
 * and the rectangles stand apart by the 2 px surface gap. A rectangle large enough for its words carries its name and
 * share in `foreground`; the rest are read by the pointer's readout, the text alternative and the table. Drawn at the
 * tile's measured width and the chart height.
 */
import { Tooltip, Treemap } from 'recharts'

import type { ValueFormat } from '@/lib/dashboards/format'

import { SURFACE_COLOUR, otherWash, scaleColour } from './chart-colours'
import type { ChartPart } from './chart-folds'
import { AREA_FILL, BAR_RADIUS, CHART_HEIGHT, FOREGROUND, MUTED, SURFACE_GAP } from './chart-marks'
import { ChartTip } from './chart-tip'

/** A rectangle carries its words only from this size up. */
const LABEL_MIN_WIDTH = 56
const LABEL_MIN_HEIGHT = 28
const LABEL_INSET = 6
const NAME_SIZE = 11.5
const SHARE_SIZE = 10.5
const LINE_GAP = 13

interface CellProps {
  readonly x?: number
  readonly y?: number
  readonly width?: number
  readonly height?: number
  readonly depth?: number
  readonly name?: string
  readonly share?: string
  readonly fill?: string
}

/** One rectangle: the whole (depth 0) draws nothing of its own. */
function TreemapCell({ x = 0, y = 0, width = 0, height = 0, depth = 0, name = '', share = '', fill }: CellProps) {
  if (depth === 0) return <g />
  const labelled = width >= LABEL_MIN_WIDTH && height >= LABEL_MIN_HEIGHT
  return (
    <g>
      <rect x={x} y={y} width={width} height={height} rx={BAR_RADIUS} fill={fill} stroke={SURFACE_COLOUR} strokeWidth={SURFACE_GAP} />
      {labelled && (
        <text x={x + LABEL_INSET} y={y + LABEL_INSET + NAME_SIZE} fontSize={NAME_SIZE} fontWeight={500} fill={FOREGROUND}>
          {name}
        </text>
      )}
      {labelled && height >= LABEL_MIN_HEIGHT + LINE_GAP && (
        <text x={x + LABEL_INSET} y={y + LABEL_INSET + NAME_SIZE + LINE_GAP} fontSize={SHARE_SIZE} fill={MUTED} className="font-mono">
          {share}
        </text>
      )}
    </g>
  )
}

export function TreemapChart({ parts, width, format }: { parts: readonly ChartPart[]; width: number; format?: ValueFormat }) {
  const data = parts.map((part) => ({
    name: part.label,
    value: part.value,
    share: part.share,
    fill: part.other ? otherWash(AREA_FILL) : scaleColour(AREA_FILL),
  }))
  return (
    <Treemap width={width} height={CHART_HEIGHT} data={data} dataKey="value" nameKey="name" isAnimationActive={false} content={<TreemapCell />}>
      <Tooltip content={<ChartTip format={format} />} isAnimationActive={false} />
    </Treemap>
  )
}
