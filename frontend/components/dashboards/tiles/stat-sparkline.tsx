'use client'

/**
 * PRD-300, more chart kinds (14 Dec 2026) — a `Stat`'s trend: the figure's recent course as a small line under it,
 * the full width of the tile and 32 px tall, in the quiet ink (`muted-foreground`, the chart line's 2 px), its last
 * point, the current one, a dot in `chart-1` with a ring in the card's colour. No axis and no grid: the figure above it
 * is the number. The pointer shows each point's readout; a screen reader hears its span and where it went, "Trend, 28
 * Sep to 14 Dec: from 120 to 186". Fewer than two points draw no line (the measured box stays, hidden). Drawn at the
 * tile's measured width.
 */
import { useRef } from 'react'
import { Line, LineChart, ReferenceDot, Tooltip, XAxis, YAxis } from 'recharts'

import { TREND_POINTS_MAX } from '@/lib/a2ui/limits'
import { formatValue, type ValueFormat } from '@/lib/dashboards/format'
import { trendAlt } from '@/lib/dashboards/labels-chart-view'

import { SERIES_COLOURS, SURFACE_COLOUR } from './chart-colours'
import { pointsOf, type ChartPoint } from './chart-data'
import { BORDER, DOT_RADIUS, LINE_WIDTH, MUTED, SURFACE_GAP } from './chart-marks'
import { ChartTip } from './chart-tip'
import { useElementWidth } from './use-element-width'

export const SPARKLINE_HEIGHT = 32
const LEAST_POINTS = 2
const ROOM = DOT_RADIUS + SURFACE_GAP
const MARGIN = { top: ROOM, right: ROOM, bottom: ROOM, left: ROOM }
const ACCENT = SERIES_COLOURS[0]

/** The trend's points as drawn: at most the catalogue's 31, the newest kept. */
export function trendPointsOf(trend: unknown): readonly ChartPoint[] {
  const points = pointsOf(trend)
  return points.slice(Math.max(points.length - TREND_POINTS_MAX, 0))
}

/** The trend's text alternative, or null with fewer than two points. */
export function trendAltOf(points: readonly ChartPoint[], format?: ValueFormat): string | null {
  if (points.length < LEAST_POINTS) return null
  const first = points[0]
  const last = points[points.length - 1]
  return trendAlt(String(first.x), String(last.x), formatValue(first.y, format), formatValue(last.y, format))
}

interface LineProps {
  readonly points: readonly ChartPoint[]
  readonly width: number
  readonly format?: ValueFormat
}

function TrendLine({ points, width, format }: LineProps) {
  const last = points[points.length - 1]
  return (
    <LineChart width={width} height={SPARKLINE_HEIGHT} data={points.map((point) => ({ x: point.x, y: point.y }))} margin={MARGIN} accessibilityLayer>
      <XAxis dataKey="x" hide />
      <YAxis hide domain={['dataMin', 'dataMax']} />
      <Tooltip content={<ChartTip format={format} />} cursor={{ stroke: BORDER, strokeWidth: 1 }} isAnimationActive={false} />
      <Line type="linear" dataKey="y" stroke={MUTED} strokeWidth={LINE_WIDTH} dot={false} isAnimationActive={false} />
      <ReferenceDot x={last.x} y={last.y} r={DOT_RADIUS} fill={ACCENT} stroke={SURFACE_COLOUR} strokeWidth={SURFACE_GAP} />
    </LineChart>
  )
}

/**
 * The measured box is always drawn, hidden while there is no line: the width is measured once, when the box first
 * mounts, so a box that came only with the points would never learn its width and the line would stay blank.
 */
export function StatSparkline({ trend, format }: { trend: unknown; format?: ValueFormat }) {
  const box = useRef<HTMLDivElement>(null)
  const width = useElementWidth(box)
  const points = trendPointsOf(trend)
  const alt = trendAltOf(points, format)
  if (alt === null) return <div ref={box} hidden data-stat-trend className="w-full" />
  return (
    <div ref={box} role="img" aria-label={alt} data-stat-trend className="w-full" style={{ height: SPARKLINE_HEIGHT }}>
      {width !== null && <TrendLine points={points} width={width} format={format} />}
    </div>
  )
}
