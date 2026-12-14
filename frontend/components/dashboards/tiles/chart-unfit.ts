/**
 * PRD-300, more chart kinds (14 Dec 2026) — when a chart's figures cannot be drawn as its kind, the sentence it says in
 * its box instead (as a `Progress` says why it draws no bar): bars with a line, or a stacked chart, with one series
 * and no groups; a radar with fewer than three categories; a scatter with no pair of numbers; a heatmap with no cell;
 * a whole with nothing above zero. Only figures that are there are judged: a chart with no figures draws its empty box.
 * Pure.
 */
import type { ChartKind } from '@/lib/a2ui/limits'
import {
  HEATMAP_NEEDS_CELLS,
  NEEDS_TWO_SERIES,
  NO_WHOLE,
  RADAR_NEEDS_THREE,
  SCATTER_NEEDS_PAIRS,
} from '@/lib/dashboards/labels-chart-view'

import { xsOf, type ChartSeries } from './chart-data'
import { gridOf, isGrouped } from './chart-folds'

/** A radar needs this many categories to draw a shape. */
export const RADAR_LEAST = 3
/** A radar draws at most this many categories. */
export const RADAR_MOST = 12

type Check = (series: readonly ChartSeries[]) => string | null

/** True when some point of any series is a pair of numbers. */
export function hasPairs(series: readonly ChartSeries[]): boolean {
  return series.some((one) => one.points.some((point) => typeof point.x === 'number'))
}

const needsTwo: Check = (series) => (series.length < 2 ? NEEDS_TWO_SERIES : null)
const needsTwoOrGroups: Check = (series) => (series.length < 2 && !isGrouped(series) ? NEEDS_TWO_SERIES : null)
const needsWhole: Check = (series) => ((series[0]?.points ?? []).some((point) => point.y > 0) ? null : NO_WHOLE)

/** Each kind's check; the kinds with none draw whatever points they are given. */
const CHECKS: Readonly<Partial<Record<ChartKind, Check>>> = {
  'bar-line': needsTwo,
  'bar-stacked': needsTwoOrGroups,
  'area-stacked': needsTwoOrGroups,
  radar: (series) => (xsOf(series).length < RADAR_LEAST ? RADAR_NEEDS_THREE : null),
  scatter: (series) => (hasPairs(series) ? null : SCATTER_NEEDS_PAIRS),
  heatmap: (series) => (gridOf(series) === null ? HEATMAP_NEEDS_CELLS : null),
  parts: needsWhole,
  pie: needsWhole,
  donut: needsWhole,
  treemap: needsWhole,
  funnel: needsWhole,
}

/** Why the figures cannot be drawn as `kind`, or null when they can. */
export function unfitReason(kind: ChartKind, series: readonly ChartSeries[]): string | null {
  return CHECKS[kind]?.(series) ?? null
}
