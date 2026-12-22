/**
 * PRD-300, more chart kinds (14 Dec 2026) — a chart's figures as a table: what "Show the figures" swaps the chart for
 * (the 14 Dec ruling 4, through the Table's own view) and what the screen reader's table reads (./chart-table.tsx).
 * Every value the chart holds, never folded: only the picture folds into "Other". A row per point (x along the bars,
 * lines and areas, or category of a radar) with a column per series, and for a stack drawn from one grouped series a
 * column per group, every group; a row per part of a whole (parts, pie, donut, treemap), every part, with its value
 * and its share of the true whole (the parts above zero), a part at zero or below last and with no share, as the
 * picture does not draw it;
 * a row per funnel stage with its share of the first, the stages at zero or below last and with no share; a row per scatter point with its series, name and two numbers;
 * a row per heatmap cell. Figure columns carry the chart's format, so they are written and aligned as a Table's are.
 * Pure.
 */
import type { ChartKind } from '@/lib/a2ui/limits'
import type { ValueFormat } from '@/lib/dashboards/format'
import { FIGURE_HEADS } from '@/lib/dashboards/labels-chart-view'
import type { Fields } from '@/lib/described-pages/guards'

import { rowsOf, seriesKey, type ChartSeries } from './chart-data'
import { funnelStages, groupedSeries, isDrawable, isStacked } from './chart-folds'
import type { TableColumn } from './table-data'

export interface ChartFigures {
  readonly columns: readonly TableColumn[]
  readonly rows: readonly Fields[]
}

const PLAIN: ValueFormat = { style: 'number' }
const SHARE: ValueFormat = { style: 'percent', digits: 0 }
const WHOLE_KINDS: ReadonlySet<ChartKind> = new Set<ChartKind>(['parts', 'pie', 'donut', 'treemap'])
const X = 'x'
const Y = 'y'
const SHARE_KEY = 'share'
const SERIES_KEY = 'series'
const NAME_KEY = 'name'
const GROUP_KEY = 'group'

function figureFormat(format?: ValueFormat): ValueFormat {
  return format ?? PLAIN
}

function pointFigures(kind: ChartKind, series: readonly ChartSeries[], format?: ValueFormat): ChartFigures {
  const drawn = isStacked(kind) ? groupedSeries(series) : series
  const head = kind === 'radar' ? FIGURE_HEADS.category : FIGURE_HEADS.point
  const columns = [{ key: X, label: head }, ...drawn.map((one, index) => ({ key: seriesKey(index), label: one.label, format: figureFormat(format) }))]
  return { columns, rows: rowsOf(drawn) }
}

/** The rows of the values a whole or a funnel does not draw: each with no share. */
function undrawnRows(series: readonly ChartSeries[]): readonly Fields[] {
  const undrawn = (series[0]?.points ?? []).filter((point) => !isDrawable(point))
  return undrawn.map((point) => ({ [X]: String(point.x), [Y]: point.y, [SHARE_KEY]: null }))
}

function wholeFigures(series: readonly ChartSeries[], format?: ValueFormat): ChartFigures {
  const first = series[0]
  const positive = (first?.points ?? []).filter(isDrawable)
  const whole = positive.reduce((sum, point) => sum + point.y, 0)
  const drawn = positive.map((point) => ({ [X]: String(point.x), [Y]: point.y, [SHARE_KEY]: whole === 0 ? 0 : point.y / whole }))
  return {
    columns: [{ key: X, label: FIGURE_HEADS.part }, { key: Y, label: first?.label ?? '', format: figureFormat(format) }, { key: SHARE_KEY, label: FIGURE_HEADS.share, format: SHARE }],
    rows: [...drawn, ...undrawnRows(series)],
  }
}

function funnelFigures(series: readonly ChartSeries[], format?: ValueFormat): ChartFigures {
  const { stages } = funnelStages(series, format, Number.POSITIVE_INFINITY)
  const first = stages[0]?.value ?? 0
  const drawn = stages.map((stage) => ({ [X]: stage.label, [Y]: stage.value, [SHARE_KEY]: first === 0 ? 0 : stage.value / first }))
  return {
    columns: [{ key: X, label: FIGURE_HEADS.stage }, { key: Y, label: series[0]?.label ?? '', format: figureFormat(format) }, { key: SHARE_KEY, label: FIGURE_HEADS.share, format: SHARE }],
    rows: [...drawn, ...undrawnRows(series)],
  }
}

function scatterFigures(series: readonly ChartSeries[], format?: ValueFormat): ChartFigures {
  return {
    columns: [
      { key: SERIES_KEY, label: FIGURE_HEADS.series },
      { key: NAME_KEY, label: FIGURE_HEADS.name },
      { key: X, label: FIGURE_HEADS.across, format: PLAIN },
      { key: Y, label: FIGURE_HEADS.up, format: figureFormat(format) },
    ],
    rows: series.flatMap((one) =>
      one.points.map((point) => ({ [SERIES_KEY]: one.label, [NAME_KEY]: point.label === undefined ? '' : String(point.label), [X]: point.x, [Y]: point.y })),
    ),
  }
}

function heatmapFigures(series: readonly ChartSeries[], format?: ValueFormat): ChartFigures {
  const first = series[0]
  return {
    columns: [{ key: GROUP_KEY, label: FIGURE_HEADS.row }, { key: X, label: FIGURE_HEADS.column }, { key: Y, label: first?.label ?? '', format: figureFormat(format) }],
    rows: (first?.points ?? []).flatMap((point) => (point.group === undefined ? [] : [{ [GROUP_KEY]: String(point.group), [X]: String(point.x), [Y]: point.y }])),
  }
}

/** The chart's figures as a table (module docstring). */
export function figuresOf(kind: ChartKind, series: readonly ChartSeries[], format?: ValueFormat): ChartFigures {
  if (WHOLE_KINDS.has(kind)) return wholeFigures(series, format)
  if (kind === 'funnel') return funnelFigures(series, format)
  if (kind === 'scatter') return scatterFigures(series, format)
  if (kind === 'heatmap') return heatmapFigures(series, format)
  return pointFigures(kind, series, format)
}
