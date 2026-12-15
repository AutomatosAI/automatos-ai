'use client'

/**
 * PRD-300 §5.2 (US-210) — `bar`, `line` and `area` with the app's chart library, in the design's look: series in
 * `chart-1` to `chart-5` in order; axes and grid in `border`, four grid lines; the small mono labels in
 * `muted-foreground`; bars side by side in series order, at most 46 px wide; each line named at its end, the second
 * and later lines dashed in turn; an area filled at 16 % of its colour. Drawn at the tile's own measured width, so
 * the axis text keeps its size on any screen. No animation, no shadow, no picture. A bar chart of one series that
 * colours each bar (`colourEachBar`) gives each bar its own fill, in order (./chart-data.ts `barFillsOf`).
 */
import type { ReactNode } from 'react'
import { Area, Bar, CartesianGrid, Cell, ComposedChart, LabelList, Line, ReferenceLine, XAxis, YAxis } from 'recharts'

import type { ChartKind } from '@/lib/a2ui/limits'
import { formatValue, type ValueFormat } from '@/lib/dashboards/format'
import type { FeedThresholds } from '@/lib/dashboards/types'

import { SERIES_COLOURS, SERIES_DASHES, barFillsOf, rowsOf, seriesKey, type ChartSeries } from './chart-data'

export const CHART_HEIGHT = 190
const GRID_LINES = 4
const BAR_MAX = 46
const AREA_FILL = 0.16
const LINE_WIDTH = 2
const BORDER = 'hsl(var(--border))'
const MUTED = 'hsl(var(--muted-foreground))'
const WARN_INK = 'hsl(var(--warn-ink))'
const DESTRUCTIVE = 'hsl(var(--destructive))'
const TICK = { fontSize: 10.5, fill: MUTED, className: 'font-mono' }
const MARGIN = { top: 10, right: 56, bottom: 0, left: 0 }
const END_LABEL_GAP = 6

interface EndLabelProps {
  readonly x?: number | string
  readonly y?: number | string
  readonly index?: number
}

/** A line's name at its last point, so the line is named where it ends and not by its colour alone. */
function endLabel(name: string, last: number) {
  return function EndLabel({ x, y, index }: EndLabelProps): ReactNode {
    if (index !== last || typeof x !== 'number' || typeof y !== 'number') return null
    return (
      <text x={x + END_LABEL_GAP} y={y} dy={4} fontSize={11.5} fontWeight={500} fill="hsl(var(--foreground))">
        {name}
      </text>
    )
  }
}

/** One series' bars: in its colour, or each bar in its own fill when `fills` is given. */
function barMark(key: string, one: ChartSeries, colour: string, fills: readonly string[] | null) {
  return (
    <Bar key={key} dataKey={key} name={one.label} fill={colour} maxBarSize={BAR_MAX} radius={[2, 2, 0, 0]} isAnimationActive={false}>
      {fills?.map((fill, at) => <Cell key={at} fill={fill} />)}
    </Bar>
  )
}

function seriesMark(kind: Exclude<ChartKind, 'parts'>, one: ChartSeries, index: number, last: number, fills: readonly string[] | null) {
  const key = seriesKey(index)
  const colour = SERIES_COLOURS[index]
  if (kind === 'bar') return barMark(key, one, colour, fills)
  const line = { dataKey: key, name: one.label, stroke: colour, strokeWidth: LINE_WIDTH, strokeDasharray: SERIES_DASHES[index], dot: false, isAnimationActive: false }
  const label = <LabelList dataKey={key} content={endLabel(one.label, last)} />
  if (kind === 'area') {
    return <Area key={key} type="linear" {...line} fill={colour} fillOpacity={AREA_FILL}>{label}</Area>
  }
  return <Line key={key} type="linear" {...line}>{label}</Line>
}

export interface CartesianChartProps {
  readonly kind: Exclude<ChartKind, 'parts'>
  readonly series: readonly ChartSeries[]
  readonly format?: ValueFormat
  readonly width: number
  /** Each bar its own colour: honoured on bars with one series. */
  readonly colourEachBar?: boolean
  readonly thresholds?: FeedThresholds | null
}

export function CartesianChart({ kind, series, format, width, colourEachBar, thresholds }: CartesianChartProps) {
  const rows = rowsOf(series)
  const fills = barFillsOf(kind, series, colourEachBar)
  const axisFormat: ValueFormat = { style: 'number', ...format, compact: true }
  return (
    <ComposedChart width={width} height={CHART_HEIGHT} data={[...rows]} margin={MARGIN}>
      <CartesianGrid vertical={false} stroke={BORDER} strokeDasharray="2 3" />
      <XAxis dataKey="x" tick={TICK} tickLine={false} axisLine={{ stroke: BORDER }} interval="preserveStartEnd" minTickGap={8} />
      <YAxis
        tick={TICK}
        tickLine={false}
        axisLine={false}
        tickCount={GRID_LINES + 1}
        width={40}
        tickFormatter={(value: number) => formatValue(value, axisFormat)}
      />
      {thresholds?.warn !== undefined && (
        <ReferenceLine
          y={thresholds.warn}
          ifOverflow="extendDomain"
          stroke={WARN_INK}
          strokeDasharray="4 4"
          label={{ value: 'Warn', position: 'insideTopRight', fill: WARN_INK, fontSize: 10.5 }}
        />
      )}
      {thresholds?.critical !== undefined && (
        <ReferenceLine
          y={thresholds.critical}
          ifOverflow="extendDomain"
          stroke={DESTRUCTIVE}
          strokeDasharray="4 4"
          label={{ value: 'Critical', position: 'insideTopRight', fill: DESTRUCTIVE, fontSize: 10.5 }}
        />
      )}
      {series.map((one, index) => seriesMark(kind, one, index, rows.length - 1, fills))}
    </ComposedChart>
  )
}
