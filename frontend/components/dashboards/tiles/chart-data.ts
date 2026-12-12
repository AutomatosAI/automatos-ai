/**
 * PRD-300 §5.2 (US-210) — a `Chart`'s series read for drawing, and its text alternative. Every point is checked
 * where it is read (a bound series arrives as whatever the data model holds). Pure.
 *
 * - Series take `chart-1` to `chart-5` in order; a second line and each one after it gets its own dash, so lines
 *   differ without colour. A colour never says good or bad.
 * - `parts` draws the first series' points as parts of one whole, at most five: with more, the five largest, and the
 *   footer says how many there were. It never invents an "Other" part.
 * - The text alternative names the tile, its span (the first and last x) and its kind.
 * - `colourEachBar` (12 Dec): a bar chart of one series may colour each bar, in order, with the theme's chart colours,
 *   the colours the parts of a whole take, starting again after the fifth. On any other kind, or with two or more
 *   series (each series is then its own colour), it is ignored.
 */
import { SERIES, type ChartKind } from '@/lib/a2ui/limits'
import { formatValue, type ValueFormat } from '@/lib/dashboards/format'
import { CHART_KIND_ALT, chartAlt, partAlt } from '@/lib/dashboards/labels'
import { isRecord } from '@/lib/described-pages/guards'

export interface ChartPoint {
  readonly x: string | number
  readonly y: number
}

export interface ChartSeries {
  readonly label: string
  readonly points: readonly ChartPoint[]
}

export interface ChartPart {
  readonly label: string
  readonly value: number
  /** The written value, by the chart's format. */
  readonly shown: string
  /** The share of the whole, "42%". */
  readonly share: string
  /** The part's place among those drawn: its colour. */
  readonly index: number
}

/** The series colours, in order: the theme's chart tokens. */
export const SERIES_COLOURS: readonly string[] = [
  'hsl(var(--chart-1))',
  'hsl(var(--chart-2))',
  'hsl(var(--chart-3))',
  'hsl(var(--chart-4))',
  'hsl(var(--chart-5))',
]
/** Solid, dashed, dotted, dash-dot, long dash: the second line and each after it differ without colour. */
export const SERIES_DASHES: readonly (string | undefined)[] = [undefined, '5 4', '1.5 3', '6 3 1.5 3', '10 4']
export const PARTS_MAX = SERIES.max
const SHARE_FORMAT: ValueFormat = { style: 'percent', digits: 0 }

function readPoint(value: unknown): ChartPoint | null {
  if (!isRecord(value)) return null
  const { x, y } = value
  if (typeof y !== 'number' || !Number.isFinite(y)) return null
  if (typeof x === 'string') return { x, y }
  return typeof x === 'number' && Number.isFinite(x) ? { x, y } : null
}

/** A series' points as drawn: what is not a point is left out. */
export function pointsOf(value: unknown): readonly ChartPoint[] {
  if (!Array.isArray(value)) return []
  return value.flatMap((item) => {
    const point = readPoint(item)
    return point === null ? [] : [point]
  })
}

/** The chart's series, read; a series with no label is left out. */
export function seriesOf(value: unknown): readonly ChartSeries[] {
  if (!Array.isArray(value)) return []
  return value.slice(0, SERIES.max).flatMap((item) => {
    if (!isRecord(item) || typeof item.label !== 'string') return []
    return [{ label: item.label, points: pointsOf(item.points) }]
  })
}

/** True when any series has a point to draw. */
export function hasPoints(series: readonly ChartSeries[]): boolean {
  return series.some((one) => one.points.length > 0)
}

/** The first and last x across the series, as written: the chart's span, or null with no point. */
export function spanOf(series: readonly ChartSeries[]): readonly [string, string] | null {
  const points = series.find((one) => one.points.length > 0)?.points
  if (points === undefined) return null
  return [String(points[0].x), String(points[points.length - 1].x)]
}

/** The parts drawn of the first series: at most five, the largest when there are more, in their own order. */
export function partsOf(series: readonly ChartSeries[], format?: ValueFormat): readonly ChartPart[] {
  const points = (series[0]?.points ?? []).filter((point) => point.y > 0)
  const kept = new Set([...points].sort((a, b) => b.y - a.y).slice(0, PARTS_MAX))
  const drawn = points.filter((point) => kept.has(point))
  const whole = drawn.reduce((sum, point) => sum + point.y, 0)
  return drawn.map((point, index) => ({
    label: String(point.x),
    value: point.y,
    shown: formatValue(point.y, format),
    share: formatValue(whole === 0 ? 0 : point.y / whole, SHARE_FORMAT),
    index,
  }))
}

/** How many parts the first series has in all (to say "Showing 5 of 7"). */
export function partsInAll(series: readonly ChartSeries[]): number {
  return (series[0]?.points ?? []).filter((point) => point.y > 0).length
}

/** The chart's text alternative: the tile, its span and its kind; for parts, each part and its share. */
export function chartAltOf(label: string, kind: ChartKind, series: readonly ChartSeries[], format?: ValueFormat): string {
  if (kind !== 'parts') return chartAlt(label, CHART_KIND_ALT[kind], spanOf(series))
  const parts = partsOf(series, format).map((part) => partAlt(part.label, part.share))
  const words = parts.length === 0 ? CHART_KIND_ALT.parts : `${CHART_KIND_ALT.parts}: ${parts.join(', ')}`
  return chartAlt(label, words, null)
}

/** Rows keyed by x, one value per series (`s0`, `s1`…), as the chart library draws a set of series together. */
export function rowsOf(series: readonly ChartSeries[]): readonly Readonly<Record<string, string | number>>[] {
  const xs = [...new Set(series.flatMap((one) => one.points.map((point) => point.x)))]
  return xs.map((x) => {
    const values = series.flatMap((one, index) => {
      const point = one.points.find((candidate) => candidate.x === x)
      return point === undefined ? [] : [[seriesKey(index), point.y] as const]
    })
    return Object.freeze({ x, ...Object.fromEntries(values) })
  })
}

/** The key of the series at `index` in `rowsOf`'s rows. */
export function seriesKey(index: number): string {
  return `s${index}`
}

/** The fill of each bar in order when a bar chart colours each bar (module docstring), or null when its bars take their
 * series' colour. */
export function barFillsOf(kind: ChartKind, series: readonly ChartSeries[], colourEachBar: boolean | undefined): readonly string[] | null {
  if (colourEachBar !== true || kind !== 'bar' || series.length !== 1) return null
  return rowsOf(series).map((_row, index) => SERIES_COLOURS[index % SERIES_COLOURS.length])
}
