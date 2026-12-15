/**
 * PRD-300, more chart kinds (14 Dec 2026) — the footer under a chart that draws fewer figures than it holds: bars across
 * past twelve categories, a radar past twelve, a funnel past eight stages, a scatter of one series whose feed held more
 * points than it gave (its shaped data's `total`), a heatmap too narrow for every date column. A whole that folds into "Other" needs
 * none: Other says how many it holds. Pure.
 *
 * Telemetry follow-up (15 Dec 2026): a chart that binds fewer series than its feed's query answered (a telemetry series
 * answer's `series` list, the only shaped data that holds one) says "Showing 1 of 3 series", when its kind has no note
 * of its own. A chat card checks one series at its trial; the query may answer more later. The chart's view also puts
 * this note under its table of figures (./chart-view.tsx), which holds the drawn series only.
 */
import type { ChartKind } from '@/lib/a2ui/limits'
import { showing } from '@/lib/dashboards/labels'
import { showingColumns, showingSeries } from '@/lib/dashboards/labels-chart-view'
import type { FeedData } from '@/lib/dashboards/types'

import { HORIZONTAL_MOST } from './chart-cartesian'
import { hasPoints, xsOf, type ChartSeries } from './chart-data'
import { FUNNEL_MOST, funnelStages, gridOf } from './chart-folds'
import { columnFit } from './chart-heatmap-fit'
import { RADAR_MOST } from './chart-unfit'
import { totalOf } from './table-data'

type Note = (series: readonly ChartSeries[], width: number | null, data: FeedData | null | undefined) => string | null

function cutAt(most: number): Note {
  return (series) => {
    const all = xsOf(series).length
    return all > most ? showing(most, all) : null
  }
}

const NOTES: Readonly<Partial<Record<ChartKind, Note>>> = {
  'bar-horizontal': cutAt(HORIZONTAL_MOST),
  radar: cutAt(RADAR_MOST),
  funnel: (series) => {
    const { inAll } = funnelStages(series)
    return inAll > FUNNEL_MOST ? showing(FUNNEL_MOST, inAll) : null
  },
  scatter: (series, _width, data) => {
    // The feed's `total` is one feed's: it says nothing true of several series, each from its own feed.
    if (series.length !== 1) return null
    const given = series[0].points.length
    const total = totalOf(data)
    return total !== null && total > given ? showing(given, total) : null
  },
  heatmap: (series, width) => {
    const columns = gridOf(series)?.columns ?? []
    const { shown } = columnFit(columns, width)
    return shown < columns.length ? showingColumns(shown, columns.length) : null
  },
}

/** "Showing 1 of 3 series" when the feed's data holds a `series` list longer than the series the chart draws, else
 * null. `data` may be null or hold anything: only a list counts. A chart with nothing to draw (its tile's state line
 * says why) says nothing. */
export function seriesNoteOf(series: readonly ChartSeries[], data: FeedData | null | undefined): string | null {
  const answered = data?.series
  if (!Array.isArray(answered) || !hasPoints(series)) return null
  return answered.length > series.length ? showingSeries(series.length, answered.length) : null
}

/** The chart's footer, or null when it draws every figure it holds: its kind's own note first, else the series note. */
export function chartNoteOf(kind: ChartKind, series: readonly ChartSeries[], width: number | null, data: FeedData | null | undefined): string | null {
  return NOTES[kind]?.(series, width, data) ?? seriesNoteOf(series, data)
}
