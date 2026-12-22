/**
 * PRD-300 §5.2 (US-210), more chart kinds (14 Dec 2026) — every chart's text alternative, by its kind: the tile's
 * label, then what the chart is and what it holds, so a screen reader hears it without the picture. Pure.
 *
 * - Bars, lines, areas: the span (the first and last x) and the kind, as before; the kinds that compare series (bars
 *   across, stacked, bars with a line) also say how many series.
 * - Parts of a whole, pie, donut, treemap: each part and its share of the true whole, Other included.
 * - Funnel: each stage, its value and its share of the first.
 * - Radar: how many categories. Scatter: how many points it plots (pairs of numbers). Heatmap: its rows, its columns, the least and the most.
 *
 * The screen reader's table (./chart-table.tsx) carries every value of every kind.
 */
import type { ChartKind } from '@/lib/a2ui/limits'
import { formatValue, type ValueFormat } from '@/lib/dashboards/format'
import { CHART_KIND_ALT } from '@/lib/dashboards/labels'
import {
  chartAlt,
  ofCategories,
  ofCells,
  ofPoints,
  ofSeries,
  partAlt,
  partsAlt,
  stageAlt,
} from '@/lib/dashboards/labels-chart-view'

import { hasPoints, spanOf, xsOf, type ChartSeries } from './chart-data'
import { TREEMAP_MOST, drawnSeries, funnelStages, gridOf, partsOf } from './chart-folds'

type Words = (series: readonly ChartSeries[], format?: ValueFormat) => string

const OLD_KINDS: ReadonlySet<ChartKind> = new Set<ChartKind>(['bar', 'line', 'area'])

function partsWords(kind: ChartKind, most?: number): Words {
  return (series, format) => partsAlt(CHART_KIND_ALT[kind], partsOf(series, format, most).map((part) => partAlt(part.label, part.share)))
}

/** The kind, and how many series it compares when it compares two or more. */
function seriesWords(kind: ChartKind): Words {
  return (series) => {
    const count = drawnSeries(kind, series).length
    return count < 2 ? CHART_KIND_ALT[kind] : ofSeries(CHART_KIND_ALT[kind], count)
  }
}

const funnelWords: Words = (series, format) =>
  partsAlt(CHART_KIND_ALT.funnel, funnelStages(series, format).stages.map((stage) => stageAlt(stage.label, stage.shown, stage.share)))

const heatmapWords: Words = (series, format) => {
  const grid = gridOf(series)
  if (grid === null) return CHART_KIND_ALT.heatmap
  return ofCells(CHART_KIND_ALT.heatmap, grid.rows.length, grid.columns.length, formatValue(grid.least, format), formatValue(grid.most, format))
}

/** The words after the label, for the kinds that do not say a span. */
const WHAT_IT_HOLDS: Readonly<Partial<Record<ChartKind, Words>>> = {
  parts: partsWords('parts'),
  pie: partsWords('pie'),
  donut: partsWords('donut'),
  treemap: partsWords('treemap', TREEMAP_MOST),
  funnel: funnelWords,
  radar: (series) => ofCategories(CHART_KIND_ALT.radar, xsOf(series).length),
  scatter: (series) => ofPoints(CHART_KIND_ALT.scatter, series.reduce((sum, one) => sum + one.points.filter((point) => typeof point.x === 'number').length, 0)),
  heatmap: heatmapWords,
}

/** The chart's text alternative (module docstring). */
export function chartAltOf(label: string, kind: ChartKind, series: readonly ChartSeries[], format?: ValueFormat): string {
  const holds = WHAT_IT_HOLDS[kind]
  if (!hasPoints(series)) return chartAlt(label, CHART_KIND_ALT[kind], null)
  if (holds !== undefined) return chartAlt(label, holds(series, format), null)
  const words = OLD_KINDS.has(kind) ? CHART_KIND_ALT[kind] : seriesWords(kind)(series, format)
  return chartAlt(label, words, spanOf(series))
}
