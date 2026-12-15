/**
 * PRD-300 §5.2 (US-210) — a `Chart`'s series read for drawing. Every point is checked where it is read (a bound series
 * arrives as whatever the data model holds): `x` and `y` always, and the two keys the newer kinds read (14 Dec 2026),
 * `group` (a heatmap's row, a stack's segment) and `label` (a scatter point's name), kept when they are text or a
 * number. Pure.
 *
 * The colours are in ./chart-colours.ts, the folds into "Other" and the grids in ./chart-folds.ts, the text
 * alternatives in ./chart-alt.ts.
 */
import { SERIES } from '@/lib/a2ui/limits'
import { isRecord } from '@/lib/described-pages/guards'

export type PointKey = string | number

export interface ChartPoint {
  readonly x: PointKey
  readonly y: number
  /** A heatmap's row, or the segment of a stack drawn from one series. */
  readonly group?: PointKey
  /** A scatter point's name. */
  readonly label?: PointKey
}

export interface ChartSeries {
  readonly label: string
  readonly points: readonly ChartPoint[]
  /** True for the series the smaller ones fold into past the five colours: drawn in the "Other" colour. */
  readonly other?: boolean
}

function keyOf(value: unknown): PointKey | null {
  if (typeof value === 'string') return value
  return typeof value === 'number' && Number.isFinite(value) ? value : null
}

/** The optional keys a point keeps: only those that are text or a number. */
function extrasOf(value: Readonly<Record<string, unknown>>): Pick<ChartPoint, 'group' | 'label'> {
  const group = keyOf(value.group)
  const label = keyOf(value.label)
  return { ...(group === null ? {} : { group }), ...(label === null ? {} : { label }) }
}

function readPoint(value: unknown): ChartPoint | null {
  if (!isRecord(value)) return null
  const { y } = value
  if (typeof y !== 'number' || !Number.isFinite(y)) return null
  const x = keyOf(value.x)
  return x === null ? null : { x, y, ...extrasOf(value) }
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

/** Every x across the series, once each, in the order they first come. */
export function xsOf(series: readonly ChartSeries[]): readonly PointKey[] {
  return [...new Set(series.flatMap((one) => one.points.map((point) => point.x)))]
}

/** Rows keyed by x, one value per series (`s0`, `s1`…), as the chart library draws a set of series together. */
export function rowsOf(series: readonly ChartSeries[]): readonly Readonly<Record<string, string | number>>[] {
  return xsOf(series).map((x) => {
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
