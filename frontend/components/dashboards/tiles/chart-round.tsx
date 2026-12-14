'use client'

/**
 * PRD-300, more chart kinds (14 Dec 2026) — `pie` and `donut`: one whole split into at most five parts (the four
 * largest and "Other" past that, every share of the true whole: ./chart-folds.ts), each in its chart colour in order,
 * starting at twelve o'clock and going clockwise. The slices touch with a 2 px gap in the card's colour and the
 * corners the bars have. Beside the ring (under it on a narrow tile) the list of label, value and per cent, so it
 * reads without colour. The pointer over a slice shows its readout. Drawn at the tile's measured width; unmeasured
 * (no `ResizeObserver`), the list alone.
 */
import { Cell, Pie, PieChart, Tooltip } from 'recharts'

import type { ValueFormat } from '@/lib/dashboards/format'
import { cn } from '@/lib/utils'

import { SURFACE_COLOUR } from './chart-colours'
import type { ChartPart } from './chart-folds'
import { BAR_RADIUS, CHART_HEIGHT, NARROW_UNDER, SURFACE_GAP } from './chart-marks'
import { PartList } from './chart-part-list'
import { ChartTip } from './chart-tip'

/** The ring's breathing room inside the chart's height. */
const RING_INSET = 16
/** A donut's hole, as a share of its radius. */
const DONUT_HOLE = 0.62
/** From medium width up the ring takes at most this share of the width, the list the rest. */
const RING_SHARE = 0.5
const TOP = 90
const FULL_TURN = 360

export interface RoundChartProps {
  readonly kind: 'pie' | 'donut'
  readonly parts: readonly ChartPart[]
  readonly width: number | null
  readonly format?: ValueFormat
}

/** The ring's diameter: never past the chart height, half the width beside the list, the width under it. */
export function ringDiameter(width: number): number {
  const room = width < NARROW_UNDER ? width : Math.round(width * RING_SHARE)
  return Math.max(Math.min(CHART_HEIGHT - RING_INSET, room), 0)
}

function Ring({ kind, parts, diameter, format }: Omit<RoundChartProps, 'width'> & { diameter: number }) {
  const outer = diameter / 2
  return (
    <PieChart width={diameter} height={diameter} accessibilityLayer>
      <Pie
        data={[...parts]}
        dataKey="value"
        nameKey="label"
        innerRadius={kind === 'donut' ? Math.round(outer * DONUT_HOLE) : 0}
        outerRadius={outer}
        startAngle={TOP}
        endAngle={TOP - FULL_TURN}
        cornerRadius={BAR_RADIUS}
        stroke={SURFACE_COLOUR}
        strokeWidth={SURFACE_GAP}
        isAnimationActive={false}
      >
        {parts.map((part) => (
          <Cell key={part.index} fill={part.colour} />
        ))}
      </Pie>
      <Tooltip content={<ChartTip format={format} />} isAnimationActive={false} />
    </PieChart>
  )
}

export function RoundChart({ kind, parts, width, format }: RoundChartProps) {
  const narrow = width !== null && width < NARROW_UNDER
  return (
    <div className={cn('flex min-w-0 gap-4', narrow ? 'flex-col items-center' : 'items-center')}>
      {width !== null && <Ring kind={kind} parts={parts} diameter={ringDiameter(width)} format={format} />}
      <div className={cn('min-w-0 flex-1', narrow && 'w-full')}>
        <PartList parts={parts} />
      </div>
    </div>
  )
}
