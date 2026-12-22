/**
 * PRD-300, more chart kinds (14 Dec 2026) — a chart's figures shaped for the kinds that do not draw them as they come.
 * Pure.
 *
 * - Parts of a whole (`parts`, `pie`, `donut`; `treemap` with a larger cap): the first series' points above zero. With
 *   more parts than the chart has colours, the largest ones are kept, in their own order so a part keeps its colour
 *   while the set is stable, and the rest fold into one "Other (N more)" part in the quiet ink. Every share is of the
 *   TRUE whole, Other included (ruling 3: the parts chart used to share the five it drew, a wrong figure).
 * - Stacks drawn from one series whose points carry a `group` (a grid shape): one series per group, five at most, the
 *   rest folded into Other, by the same rule.
 * - A heatmap's grid: its columns (x), its rows (group), its cells and five equal steps between the least and the most.
 * - A funnel's stages: largest first, at most eight, each with its share of the first.
 * - What a whole or a funnel cannot draw: its values at zero or below (`notDrawnCount`), which its footer counts
 *   (./chart-notes.ts) and "Show the figures" still lists (./chart-figures.ts).
 */
import type { ChartKind } from '@/lib/a2ui/limits'
import { formatValue, type ValueFormat } from '@/lib/dashboards/format'
import { otherParts } from '@/lib/dashboards/labels-chart-view'

import { OTHER_COLOUR, RAMP_ALPHAS, colourAt } from './chart-colours'
import { xsOf, type ChartPoint, type ChartSeries, type PointKey } from './chart-data'

export interface ChartPart {
  readonly label: string
  readonly value: number
  /** The written value, by the chart's format. */
  readonly shown: string
  /** The share of the whole (of the first stage, for a funnel), "42%". */
  readonly share: string
  /** The part's place among those drawn. */
  readonly index: number
  /** Its colour: its place's chart colour, or Other's. */
  readonly colour: string
  /** True for the part the smaller ones fold into. */
  readonly other: boolean
}

/** The colours a chart has: at most this many parts or stacks are drawn before Other. */
export const PARTS_MOST = 5
/** A treemap draws at most this many rectangles before Other. */
export const TREEMAP_MOST = 12
/** A funnel draws at most this many stages. */
export const FUNNEL_MOST = 8
const SHARE_FORMAT: ValueFormat = { style: 'percent', digits: 0 }

function sumOf(points: readonly ChartPoint[]): number {
  return points.reduce((sum, point) => sum + point.y, 0)
}

/** The `count` largest of `points`, kept in their own order; the rest. */
function largestOf<T extends { readonly y: number }>(points: readonly T[], count: number): readonly [readonly T[], readonly T[]] {
  const kept = new Set([...points].sort((a, b) => b.y - a.y).slice(0, count))
  return [points.filter((point) => kept.has(point)), points.filter((point) => !kept.has(point))]
}

function partOf(point: ChartPoint, whole: number, index: number, format?: ValueFormat): ChartPart {
  return {
    label: String(point.x),
    value: point.y,
    shown: formatValue(point.y, format),
    share: formatValue(whole === 0 ? 0 : point.y / whole, SHARE_FORMAT),
    index,
    colour: colourAt(index),
    other: false,
  }
}

/** True for a point a whole or a funnel can draw: one above zero. */
export function isDrawable(point: ChartPoint): boolean {
  return point.y > 0
}

/** How many of the first series' points a whole or a funnel cannot draw: those at zero or below. */
export function notDrawnCount(series: readonly ChartSeries[]): number {
  return (series[0]?.points ?? []).filter((point) => !isDrawable(point)).length
}

/** The points above zero as parts of their whole: at most `most`, the smaller folded into Other. */
export function foldedParts(points: readonly ChartPoint[], format?: ValueFormat, most: number = PARTS_MOST): readonly ChartPart[] {
  const positive = points.filter(isDrawable)
  const whole = sumOf(positive)
  if (positive.length <= most) return positive.map((point, index) => partOf(point, whole, index, format))
  const [kept, rest] = largestOf(positive, most - 1)
  const other = { x: otherParts(rest.length), y: sumOf(rest) }
  const drawn = kept.map((point, index) => partOf(point, whole, index, format))
  return [...drawn, { ...partOf(other, whole, kept.length, format), colour: OTHER_COLOUR, other: true }]
}

/** The first series' parts. */
export function partsOf(series: readonly ChartSeries[], format?: ValueFormat, most: number = PARTS_MOST): readonly ChartPart[] {
  return foldedParts(series[0]?.points ?? [], format, most)
}

/** True when a series' points carry a `group`: a grid shape's points. */
export function isGrouped(series: readonly ChartSeries[]): boolean {
  return series.length === 1 && series[0].points.some((point) => point.group !== undefined)
}

function groupsOf(points: readonly ChartPoint[]): readonly { readonly key: string; readonly y: number }[] {
  const keys = [...new Set(points.flatMap((point) => (point.group === undefined ? [] : [String(point.group)])))]
  return keys.map((key) => ({ key, y: sumOf(points.filter((point) => String(point.group) === key)) }))
}

function summedByX(points: readonly ChartPoint[]): readonly ChartPoint[] {
  return xsOf([{ label: '', points }]).map((x) => ({ x, y: sumOf(points.filter((point) => point.x === x)) }))
}

/** The points of `points` in any of the groups `keys`. */
function inGroups(points: readonly ChartPoint[], keys: readonly { readonly key: string }[]): readonly ChartPoint[] {
  const wanted = new Set(keys.map((group) => group.key))
  return points.filter((point) => point.group !== undefined && wanted.has(String(point.group)))
}

/** A grouped series split into one series per group, EVERY group, in order: a stack's figures as a table reads them. */
export function groupedSeries(series: readonly ChartSeries[]): readonly ChartSeries[] {
  if (!isGrouped(series)) return series
  const points = series[0].points
  return groupsOf(points).map((group) => ({ label: group.key, points: summedByX(inGroups(points, [group])) }))
}

/** The series a stacked chart draws: as given, or one per group of a grouped series, five at most, then Other. */
export function stackedSeries(series: readonly ChartSeries[]): readonly ChartSeries[] {
  if (!isGrouped(series)) return series
  const points = series[0].points
  const groups = groupsOf(points)
  const [kept, rest] = groups.length <= PARTS_MOST ? [groups, []] : largestOf(groups, PARTS_MOST - 1)
  const drawn = kept.map((group) => ({ label: group.key, points: summedByX(inGroups(points, [group])) }))
  if (rest.length === 0) return drawn
  return [...drawn, { label: otherParts(rest.length), points: summedByX(inGroups(points, rest)), other: true }]
}

/** True for the kinds that stack, and so split a grouped series. */
export function isStacked(kind: ChartKind): boolean {
  return kind === 'bar-stacked' || kind === 'area-stacked'
}

/** The series a chart of `kind` draws: a stacked kind splits a grouped series into its stacks, folding past five. */
export function drawnSeries(kind: ChartKind, series: readonly ChartSeries[]): readonly ChartSeries[] {
  return isStacked(kind) ? stackedSeries(series) : series
}

export interface HeatCell {
  readonly value: number
  /** Its step on the scale, 0 (least) to 4 (most). */
  readonly step: number
}

export interface HeatGrid {
  readonly columns: readonly PointKey[]
  readonly rows: readonly PointKey[]
  readonly cells: ReadonlyMap<string, HeatCell>
  readonly least: number
  readonly most: number
  /** The six edges of the five equal steps, least to most. */
  readonly edges: readonly number[]
}

/** The key of the cell in `row` and `column`. */
export function cellKey(row: PointKey, column: PointKey): string {
  return JSON.stringify([String(row), String(column)])
}

/** The step of `value` between `least` and `most`: 0 to 4; with one value throughout, the top step. */
export function stepOf(value: number, least: number, most: number): number {
  const top = RAMP_ALPHAS.length - 1
  if (most <= least) return top
  return Math.min(Math.floor(((value - least) / (most - least)) * RAMP_ALPHAS.length), top)
}

/** A heatmap's grid from its one series' grouped points, or null when no point has a group. */
export function gridOf(series: readonly ChartSeries[]): HeatGrid | null {
  const points = (series[0]?.points ?? []).filter((point) => point.group !== undefined)
  if (points.length === 0) return null
  const values = points.map((point) => point.y)
  const least = Math.min(...values)
  const most = Math.max(...values)
  const cells = new Map(points.map((point) => [cellKey(point.group ?? '', point.x), { value: point.y, step: stepOf(point.y, least, most) }]))
  const edges = RAMP_ALPHAS.map((_alpha, at) => least + ((most - least) * at) / RAMP_ALPHAS.length)
  return {
    columns: xsOf([{ label: '', points }]),
    rows: [...new Set(points.map((point) => point.group ?? ''))],
    cells,
    least,
    most,
    edges: [...edges, most],
  }
}

/** A funnel's stages: the first series' points above zero, largest first, at most `most`; their count in all. */
export function funnelStages(
  series: readonly ChartSeries[],
  format?: ValueFormat,
  most: number = FUNNEL_MOST,
): { readonly stages: readonly ChartPart[]; readonly inAll: number } {
  const positive = (series[0]?.points ?? []).filter(isDrawable)
  const ordered = [...positive].sort((a, b) => b.y - a.y).slice(0, most)
  const first = ordered[0]?.y ?? 0
  return { stages: ordered.map((point, index) => partOf(point, first, index, format)), inAll: positive.length }
}
