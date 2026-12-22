'use client'

/**
 * PRD-300 §5.2 (US-210) — the kinds drawn on two axes, with the app's chart library: `bar`, `line` and `area` in the
 * design's look, kept exactly (the 14 Dec 2026 ruling 2), and from 14 Dec `bar-horizontal`, `bar-stacked`,
 * `area-stacked` and `bar-line` in the same marks (./chart-marks.ts).
 *
 * - Series in `chart-1` to `chart-5` in order, never cycled; a series folded from the rest is "Other", in the quiet ink.
 * - Axes and grid in `border`, four grid lines; the small mono labels in `muted-foreground`; bars side by side in series
 *   order, at most 46 px wide, their data end rounded; each line named at its end, the second and later lines dashed in
 *   turn; an area washed at 16 % of its colour. Drawn at the tile's own measured width, so the axis text keeps its size
 *   on any screen. No animation, no shadow, no picture.
 * - Stacks (one stack per x) carry a 2 px gap in the card's colour between segments; only the top segment is rounded.
 * - Bars with a line: every series but the last are bars, the last is a line, on ONE y axis: a chart has one scale.
 * - Bars across: categories down the side, at most 12 (the chart's footer says how many there were), 28 px a row.
 * - Hover on every mark: the readout (./chart-tip.tsx), a hairline at the pointer on lines and areas, a band behind
 *   the bars; the keyboard moves the readout with the arrow keys (the library's accessibility layer).
 * - A live feed's warn and critical levels are dashed lines across the value axis (./chart-thresholds.tsx).
 * - A bar chart of one series that colours each bar (`colourEachBar`) gives each bar its own fill (./chart-colours.ts).
 */
import type { ReactNode } from 'react'
import { Area, Bar, CartesianGrid, Cell, ComposedChart, LabelList, Line, Tooltip, XAxis, YAxis } from 'recharts'

import type { ChartKind } from '@/lib/a2ui/limits'
import { formatValue, type ValueFormat } from '@/lib/dashboards/format'
import type { FeedThresholds } from '@/lib/dashboards/types'

import { SURFACE_COLOUR, barFillsOf, seriesColour } from './chart-colours'
import { rowsOf, seriesKey, type ChartSeries } from './chart-data'
import {
  AREA_FILL,
  BAR_HOVER,
  BAR_MAX,
  BAR_RADIUS,
  BORDER,
  CHART_HEIGHT,
  COMPACT_MARGIN_RIGHT,
  CROSSHAIR,
  END_LABEL_CHAR_PX,
  END_LABEL_GAP,
  END_LABEL_MAX_RIGHT,
  END_LABEL_MAX_SHARE,
  FOREGROUND,
  GRID_DASH,
  GRID_LINES,
  LINE_WIDTH,
  MARGIN,
  ROW_HEIGHT,
  SERIES_DASHES,
  SURFACE_GAP,
  TICK,
  Y_AXIS_WIDTH,
} from './chart-marks'
import { thresholdLines } from './chart-thresholds'
import { ChartTip } from './chart-tip'

export const CARTESIAN_KINDS = ['bar', 'line', 'area', 'bar-horizontal', 'bar-stacked', 'area-stacked', 'bar-line'] as const
export type CartesianKind = (typeof CARTESIAN_KINDS)[number]

/** Bars across: at most this many categories, each row this tall, plus the axis. */
export const HORIZONTAL_MOST = 12
const HORIZONTAL_AXIS = 24
/** Bars across: the label column takes at most this share of the width; a label is cut to fit it. */
const LABEL_SHARE = 0.4
const LABEL_CHAR_PX = 6.5
const END_LABEL_PAD = 2
const Y_AXIS_CHAR_PX = 7
const Y_AXIS_PAD_PX = 14
const Y_AXIS_MIN_CURRENCY = 60
const Y_AXIS_MAX = 88
const ISO_MOMENT_RE = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})$/
const ONE_DAY_MS = 24 * 60 * 60 * 1000
const STACK = 'stack'
const UP: [number, number, number, number] = [BAR_RADIUS, BAR_RADIUS, 0, 0]
const ACROSS: [number, number, number, number] = [0, BAR_RADIUS, BAR_RADIUS, 0]
const SQUARE: [number, number, number, number] = [0, 0, 0, 0]

/** True for a kind drawn on two axes. */
export function isCartesian(kind: ChartKind): kind is CartesianKind {
  return (CARTESIAN_KINDS as readonly ChartKind[]).includes(kind)
}

/** The height bars across are drawn at: a row per category, never under the chart height. */
export function horizontalHeight(categories: number): number {
  return Math.max(CHART_HEIGHT, Math.min(categories, HORIZONTAL_MOST) * ROW_HEIGHT + HORIZONTAL_AXIS)
}

/**
 * Shortens verbose ISO-8601 timestamps on the X-axis to HH:MM (or "D Mon HH:MM" across days), in the reader's own time
 * zone, as the readout and the table of the same chart write them (PRD-315 2.10).
 */
export function formatCategoryTick(value: unknown, multiDay: boolean): string {
  const raw = String(value ?? '')
  if (!ISO_MOMENT_RE.test(raw)) return raw
  const d = new Date(raw)
  if (Number.isNaN(d.getTime())) return raw
  const hh = String(d.getHours()).padStart(2, '0')
  const mm = String(d.getMinutes()).padStart(2, '0')
  if (!multiDay) return `${hh}:${mm}`
  const months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
  return `${d.getDate()} ${months[d.getMonth()]} ${hh}:${mm}`
}

function seriesSpansMultipleDays(rows: readonly Record<string, unknown>[]): boolean {
  let minTs = Number.POSITIVE_INFINITY
  let maxTs = Number.NEGATIVE_INFINITY
  for (const row of rows) {
    const x = row.x
    if (typeof x !== 'string' || !ISO_MOMENT_RE.test(x)) continue
    const t = Date.parse(x)
    if (!Number.isNaN(t)) {
      if (t < minTs) minTs = t
      if (t > maxTs) maxTs = t
    }
  }
  return Number.isFinite(minTs) && Number.isFinite(maxTs) && maxTs - minTs >= ONE_DAY_MS
}

/** Dynamic left Y-axis width so currency prefixes (e.g. US$0.14) and compact units never clip. */
export function yAxisWidthOf(series: readonly ChartSeries[], format?: ValueFormat): number {
  const axisFormat: ValueFormat = { style: 'number', ...format, compact: true }
  let maxChars = 0
  for (const one of series) {
    for (const pt of one.points) {
      if (typeof pt.y === 'number' && Number.isFinite(pt.y)) {
        const len = formatValue(pt.y, axisFormat).length
        if (len > maxChars) maxChars = len
      }
    }
  }
  const measured = maxChars > 0 ? Math.ceil(maxChars * Y_AXIS_CHAR_PX) + Y_AXIS_PAD_PX : Y_AXIS_WIDTH
  const floor = format?.style === 'currency' ? Math.max(Y_AXIS_WIDTH, Y_AXIS_MIN_CURRENCY) : Y_AXIS_WIDTH
  return Math.min(Y_AXIS_MAX, Math.max(floor, measured))
}

interface EndLabelProps {
  readonly x?: number | string
  readonly y?: number | string
  readonly index?: number
}

/** Truncate an end label to fit within `maxWidth` px, keeping at least one character. */
function truncateEndLabel(name: string, maxWidth: number): string {
  const maxChars = Math.max(Math.floor(maxWidth / END_LABEL_CHAR_PX), 1)
  if (name.length <= maxChars) return name
  return `${name.slice(0, Math.max(maxChars - 1, 1))}…`
}

/** A line's name at its last point, so the line is named where it ends and not by its colour alone. */
export function endLabel(name: string, last: number, maxWidth: number) {
  const shown = truncateEndLabel(name, maxWidth)
  return function EndLabel({ x, y, index }: EndLabelProps): ReactNode {
    if (index !== last || typeof x !== 'number' || typeof y !== 'number') return null
    return (
      <text x={x + END_LABEL_GAP} y={y} dy={4} fontSize={11.5} fontWeight={500} fill={FOREGROUND}>
        <title>{name}</title>
        {shown}
      </text>
    )
  }
}

function isBarMark(kind: CartesianKind, index: number, count: number): boolean {
  if (kind === 'bar-line') return index < count - 1
  return kind === 'bar' || kind === 'bar-horizontal' || kind === 'bar-stacked'
}

/** Right margin sized to the longest end-labeled series, capped on narrow tiles, compact for bar-only kinds. */
export function rightMarginOf(kind: CartesianKind, series: readonly ChartSeries[], width: number): number {
  const endLabeled = series.filter((_one, index) => !isBarMark(kind, index, series.length))
  if (endLabeled.length === 0) return COMPACT_MARGIN_RIGHT
  const longest = Math.max(...endLabeled.map((one) => one.label.length))
  const needed = longest * END_LABEL_CHAR_PX + END_LABEL_GAP + END_LABEL_PAD
  const cap = Math.max(COMPACT_MARGIN_RIGHT, Math.min(END_LABEL_MAX_RIGHT, Math.floor(width * END_LABEL_MAX_SHARE)))
  return Math.min(cap, Math.max(MARGIN.right, needed))
}

/** A bar's corners: rounded at its data end; in a stack, only the top segment. */
function radiusOf(kind: CartesianKind, index: number, count: number): [number, number, number, number] {
  if (kind === 'bar-horizontal') return ACROSS
  if (kind === 'bar-stacked' && index < count - 1) return SQUARE
  return UP
}

interface MarkFacts {
  readonly kind: CartesianKind
  readonly one: ChartSeries
  readonly index: number
  readonly count: number
  readonly last: number
  readonly fills: readonly string[] | null
  readonly endLabelWidth: number
}

/** One series' bars: in its colour, or each bar in its own fill when `fills` is given. */
function barMark({ kind, one, index, count, fills }: MarkFacts) {
  const key = seriesKey(index)
  const stacked = kind === 'bar-stacked'
  return (
    <Bar
      key={key}
      dataKey={key}
      name={one.label}
      fill={seriesColour(one, index)}
      maxBarSize={BAR_MAX}
      radius={radiusOf(kind, index, count)}
      isAnimationActive={false}
      {...(stacked ? { stackId: STACK, stroke: SURFACE_COLOUR, strokeWidth: SURFACE_GAP } : {})}
    >
      {fills?.map((fill, at) => <Cell key={at} fill={fill} />)}
    </Bar>
  )
}

function seriesMark(facts: MarkFacts) {
  const { kind, one, index, count, last, endLabelWidth } = facts
  if (isBarMark(kind, index, count)) return barMark(facts)
  const key = seriesKey(index)
  const colour = seriesColour(one, index)
  const line = { dataKey: key, name: one.label, stroke: colour, strokeWidth: LINE_WIDTH, strokeDasharray: SERIES_DASHES[index], dot: false, isAnimationActive: false }
  const label = <LabelList dataKey={key} content={endLabel(one.label, last, endLabelWidth)} />
  if (kind === 'area' || kind === 'area-stacked') {
    const stack = kind === 'area-stacked' ? { stackId: STACK } : {}
    return <Area key={key} type="linear" {...line} {...stack} fill={colour} fillOpacity={AREA_FILL}>{label}</Area>
  }
  return <Line key={key} type="linear" {...line}>{label}</Line>
}

function hoverOf(kind: CartesianKind) {
  return kind === 'line' || kind === 'area' || kind === 'area-stacked' ? CROSSHAIR : BAR_HOVER
}

/** The value axis and the category axis: y up and x along, or turned for bars across. */
function axesOf(kind: CartesianKind, width: number, yWidth: number, multiDay: boolean, format?: ValueFormat) {
  const axisFormat: ValueFormat = { style: 'number', ...format, compact: true }
  const values = { tick: TICK, tickLine: false, tickCount: GRID_LINES + 1, tickFormatter: (value: number) => formatValue(value, axisFormat) }
  if (kind !== 'bar-horizontal') {
    return [
      <XAxis key="x" dataKey="x" tick={TICK} tickLine={false} axisLine={{ stroke: BORDER }} interval="preserveStartEnd" minTickGap={16} tickFormatter={(value: unknown) => formatCategoryTick(value, multiDay)} />,
      <YAxis key="y" {...values} axisLine={false} width={yWidth} />,
    ]
  }
  const labelWidth = Math.round(width * LABEL_SHARE)
  const chars = Math.max(Math.floor(labelWidth / LABEL_CHAR_PX), 1)
  const cut = (value: unknown) => {
    const words = String(value)
    return words.length > chars ? `${words.slice(0, Math.max(chars - 1, 1))}…` : words
  }
  return [
    <XAxis key="x" type="number" {...values} axisLine={{ stroke: BORDER }} />,
    <YAxis key="y" type="category" dataKey="x" tick={TICK} tickLine={false} axisLine={false} width={labelWidth} interval={0} tickFormatter={cut} />,
  ]
}

export interface CartesianChartProps {
  readonly kind: CartesianKind
  /** The series as drawn: a stack from one grouped series comes already split (./chart-folds.ts `stackedSeries`). */
  readonly series: readonly ChartSeries[]
  readonly format?: ValueFormat
  readonly width: number
  /** Each bar its own colour: honoured on bars with one series. */
  readonly colourEachBar?: boolean
  readonly thresholds?: FeedThresholds | null
}

export function CartesianChart({ kind, series, format, width, colourEachBar, thresholds }: CartesianChartProps) {
  const across = kind === 'bar-horizontal'
  const all = rowsOf(series)
  const rows = across ? all.slice(0, HORIZONTAL_MOST) : all
  const fills = barFillsOf(kind, series, colourEachBar)
  const height = across ? horizontalHeight(rows.length) : CHART_HEIGHT
  const yWidth = yAxisWidthOf(series, format)
  const right = rightMarginOf(kind, series, width)
  const endLabelWidth = right - END_LABEL_GAP - END_LABEL_PAD
  const multiDay = seriesSpansMultipleDays(rows)
  return (
    <ComposedChart width={width} height={height} data={[...rows]} margin={{ ...MARGIN, right }} layout={across ? 'vertical' : 'horizontal'} accessibilityLayer>
      <CartesianGrid vertical={across} horizontal={!across} stroke={BORDER} strokeDasharray={GRID_DASH} />
      {axesOf(kind, width, yWidth, multiDay, format)}
      {thresholdLines(kind, series.length, thresholds)}
      <Tooltip content={<ChartTip format={format} />} cursor={hoverOf(kind)} isAnimationActive={false} />
      {series.map((one, index) => seriesMark({ kind, one, index, count: series.length, last: rows.length - 1, fills, endLabelWidth }))}
    </ComposedChart>
  )
}
